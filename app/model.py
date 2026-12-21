"""The two models, loaded once when the process starts and shared by every request.

price_element.txt   which candidate of a page is the price (a ranking over the candidates of one page)
listing_page.txt    is this a page of one product at all, or a page full of prices
"""
import json
import os

import lightgbm as lgb
import numpy as np
from price_parser import Price

from app.features import confidence_at, element_features, has_currency, how_far_ahead, page_features, says_more_than_one_amount
from app.helpers import get_filtered_elements

MODEL_DIR = os.getenv('MODEL_DIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')

# One thread for a prediction: the requests are what runs side by side, a page is a handful of rows
_price_element = lgb.Booster(model_file=os.path.join(MODEL_DIR, 'price_element.txt'))
_listing_page = lgb.Booster(model_file=os.path.join(MODEL_DIR, 'listing_page.txt'))
with open(os.path.join(MODEL_DIR, 'info.json')) as f:
    INFO = json.load(f)
LISTING_THRESHOLD = float(os.getenv('LISTING_THRESHOLD') or INFO['listing_threshold'])
# Below this score the first pick is often not the price, see 'on_unseen_sites' in info.json
LOW_CONFIDENCE_BELOW = float(os.getenv('LOW_CONFIDENCE_BELOW') or INFO.get('low_confidence_below') or 0.0)
LOW_CONFIDENCE_FURTHER_DOWN_THAN = int(os.getenv('LOW_CONFIDENCE_FURTHER_DOWN_THAN') or 1100)


def find_price_element(size_pos, browser_width=None):
    """{'xpath', 'text', 'clean_price', 'currency', 'score', 'confidence', 'lowConfidence', 'idx', 'isListingPage', 'listingScore',
    'candidates'}

    xpath, text and idx are None when there is no answer: nothing on the page could be a price, or it is a listing page.
    idx is the place of the element in size_pos. text is the price as the page shows it, also when the page builds it
    out of several elements, so prefer it to reading the text at the xpath."""
    candidates = get_filtered_elements(size_pos)
    answer = {'xpath': None, 'text': None, 'clean_price': None, 'currency': None, 'score': 0.0, 'confidence': 0.0, 'lowConfidence': False, 'idx': None,
              'was_price': None, 'was_text': None, 'was_xpath': None, 'discount_percent': None,
              'isListingPage': False, 'listingScore': 0.0, 'candidates': len(candidates)}
    if not candidates:
        return answer

    rows = element_features(candidates, browser_width)
    scores = _price_element.predict(np.array(rows, dtype=float), num_threads=1).tolist()
    best = max(range(len(scores)), key=scores.__getitem__)
    answer['score'] = round(how_far_ahead(scores), 4)

    listing = float(_listing_page.predict(np.array([page_features(candidates, rows, scores)], dtype=float), num_threads=1)[0])
    answer['listingScore'] = round(listing, 4)
    if listing >= LISTING_THRESHOLD:
        answer['isListingPage'] = True
        return answer

    element = candidates[best]
    answer.update({'xpath': element.get('xpath'), 'text': element.get('text'), 'idx': element['original_idx']})
    answer['confidence'] = round(confidence_at(answer['score'], INFO.get('confidence_curve')), 3)
    # A number with no currency next to it can be the price, and it can be anything else: never a sure answer
    # Nor is a price far down the page: there it is as often the price of another product, on a page that does not
    # show a price of its own (sold out). 98% of the picks in the first 700px were the price, 84% of those below 1100px.
    answer['lowConfidence'] = (answer['score'] < LOW_CONFIDENCE_BELOW or not has_currency(element) or says_more_than_one_amount(element)
                               or element.get('top', 0) > LOW_CONFIDENCE_FURTHER_DOWN_THAN)
    answer.update(clean_price(element.get('text')))
    answer.update(price_it_was(element, answer['clean_price'], candidates))
    return answer


# The price with a line through it that belongs to the answer is close to it: next to it or right above or below
WAS_PRICE_WITHIN_PX = 250


def price_it_was(element, price, candidates):
    """{'was_price': 1899.0, 'was_text': '$1,899.00', 'was_xpath': ..., 'discount_percent': 13.2} when a higher price
    with a line through it is next to the answer: the product is on offer. All None when there is none."""
    none = {'was_price': None, 'was_text': None, 'was_xpath': None, 'discount_percent': None}
    if not price:
        return none
    centre = lambda e: (e.get('left', 0) + e.get('width', 0) / 2, e.get('top', 0) + e.get('height', 0) / 2)
    x, y = centre(element)
    nearest = None
    for candidate in candidates:
        if not candidate.get('strike') or candidate is element:
            continue
        cx, cy = centre(candidate)
        distance = abs(cx - x) + abs(cy - y)
        if distance > WAS_PRICE_WITHIN_PX or (nearest and distance >= nearest[0]):
            continue
        was = clean_price(candidate.get('text'))['clean_price']
        # The price it was is higher, and not absurdly so: that would be another number
        if was and price < was <= price * 20:
            nearest = (distance, candidate, was)
    if not nearest:
        return none
    _, candidate, was = nearest
    return {'was_price': was, 'was_text': candidate.get('text'), 'was_xpath': candidate.get('xpath'), 'discount_percent': round(100 * (was - price) / was, 1)}


def _load_price_function():
    """extract_price_from_filtered_text() of the restock processor of changedetection.io, so that a price is read
    here exactly as it is there and its fixes come with the package. Only that one file is loaded: the package is
    installed without what the rest of it needs."""
    import importlib.util
    try:
        package = importlib.util.find_spec('changedetectionio')
        path = os.path.join(os.path.dirname(package.origin), 'processors', 'restock_diff', 'filtered_price.py')
        spec = importlib.util.spec_from_file_location('cdio_filtered_price', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.extract_price_from_filtered_text
    except Exception:
        return None


_extract_price = _load_price_function()
PRICE_READ_BY = 'changedetection.io' if _extract_price else 'price-parser'


def clean_price(text):
    """{'clean_price': 22332.12, 'currency': '$'} for "$22.332,12" """
    if _extract_price:
        try:
            amount, currency = _extract_price(text or '')
            return {'clean_price': float(amount), 'currency': currency or None}
        except Exception:
            pass  # No price or more than one in the text, as it sees it: the plain parser may still read it
    try:
        price = Price.fromstring(text or '')
    except Exception:
        return {'clean_price': None, 'currency': None}
    return {'clean_price': price.amount_float, 'currency': price.currency or None}
