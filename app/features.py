"""What the models are given. Everything is relative to the other candidates of the same page: a price is the
number that stands out on its page, whatever the absolute sizes of that site are."""
import math
import re
from collections import Counter

ELEMENT_FEATURES = [
    'font', 'font_vs_biggest', 'bigger_fonts', 'font_vs_median',
    'top', 'centre_x', 'higher_up',
    'text_length', 'pc_numerical', 'has_currency', 'is_price_group', 'width', 'height', 'text_width',
    'candidates', 'same_text', 'digits', 'same_font_with_currency',
    'luma', 'chroma', 'red', 'green', 'blue', 'colour_differs',
    'strike', 'letters', 'odd_characters', 'is_zero', 'price_shape',
    'same_place_in_a_repeat', 'same_place_with_currency',
]

PAGE_FEATURES = [
    'candidates', 'with_currency', 'best_score', 'margin', 'near_best', 'best_font', 'best_font_vs_median', 'best_top',
    'best_same_font_with_currency', 'amounts_at_best_font', 'best_has_currency', 'best_is_price_group', 'best_centre_x',
    'currency_rows', 'biggest_currency_group',
    'best_repeats', 'biggest_repeat', 'biggest_repeat_share', 'amounts_in_biggest_repeat', 'repeats_above_best', 'price_shaped', 'distinct_amounts',
]

_NUMBER = re.compile(r'[\d.]+')
_DIGITS = re.compile(r'\d+')


def place_in_a_repeat(element):
    """The xpath without its numbers: the price of every product of a grid has the same one, li[1]/span, li[2]/span...
    The price of a product page is the only one of its kind."""
    return _DIGITS.sub('#', element.get('xpath') or '')

# "4,5/5", "(128)", "10%", "8-14", "2 x 30": a number, not a price
_ODD = re.compile(r'[/%()\-:x×*#+=]')
# Nothing but an amount, with at most a few characters of currency around it
_PRICE_SHAPE = re.compile(r"^\D{0,4}\d{1,3}(?:[ .,'\u2019\u00a0]?\d{2,3})*(?:[.,]\d{1,2})?\D{0,4}$")


def _px(value):
    found = _NUMBER.search(str(value or ''))
    try:
        return float(found.group()) if found else 0.0
    except ValueError:
        return 0.0


def _median(values):
    ordered = sorted(values)
    half = len(ordered) // 2
    return ordered[half] if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2


def element_features(candidates, browser_width=1280):
    """One row of ELEMENT_FEATURES for each candidate of one page"""
    if not candidates:
        return []
    width = float(browser_width or 1280)
    fonts = [_px(c.get('fontSize')) for c in candidates]
    tops = [c.get('top', 0) for c in candidates]
    biggest = max(max(fonts), 1.0)
    median = max(_median(fonts), 1.0)
    texts = Counter(c.get('text') for c in candidates)
    colours = [(c.get('t_r', 0), c.get('t_g', 0), c.get('t_b', 0)) for c in candidates]
    usual_colour = Counter(colours).most_common(1)[0][0]
    currency_fonts = Counter(f for f, c in zip(fonts, candidates) if c.get('hasDigitCurrency'))
    places = [place_in_a_repeat(c) for c in candidates]
    place_count = Counter(places)
    place_currency = Counter(p for p, c in zip(places, candidates) if c.get('hasDigitCurrency'))

    rows = []
    for i, c in enumerate(candidates):
        r, g, b = colours[i]
        text = c.get('text') or ''
        rows.append([
            fonts[i], fonts[i] / biggest, sum(f > fonts[i] for f in fonts), fonts[i] / median,
            tops[i], (c.get('left', 0) + c.get('width', 0) / 2) / width, sum(t < tops[i] for t in tops),
            c.get('textLength', len(text)), c.get('pcNumerical', 0), int(bool(c.get('hasDigitCurrency'))), int(bool(c.get('isPriceGroup'))),
            c.get('width', 0), c.get('height', 0), c.get('textWidth', 0),
            len(candidates), texts[c.get('text')], sum(ch.isdigit() for ch in text), currency_fonts[fonts[i]],
            0.299 * r + 0.587 * g + 0.114 * b, max(r, g, b) - min(r, g, b), r, g, b, int(colours[i] != usual_colour),
            int(bool(c.get('strike'))), sum(ch.isalpha() for ch in text), len(_ODD.findall(text)),
            int(not any(ch in '123456789' for ch in text)), int(bool(_PRICE_SHAPE.match(text.strip()))),
            place_count[places[i]], place_currency[places[i]],
        ])
    return rows


def page_features(candidates, rows, scores):
    """One row of PAGE_FEATURES: is there one price that stands out, or a page full of prices?"""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    best = order[0]
    name = {n: i for i, n in enumerate(ELEMENT_FEATURES)}
    best_row = rows[best]
    with_currency = [i for i, c in enumerate(candidates) if c.get('hasDigitCurrency')]
    best_font = best_row[name['font']]
    at_best_font = [candidates[i].get('text') for i in with_currency if rows[i][name['font']] == best_font]
    # Prices of the same size next to each other or under each other: a grid of products
    rows_of_prices = Counter(round(candidates[i].get('top', 0) / 8) for i in with_currency)
    sizes = Counter(rows[i][name['font']] for i in with_currency)
    places = [place_in_a_repeat(candidates[i]) for i in with_currency]
    repeats = Counter(places)
    biggest_place, biggest_repeat = repeats.most_common(1)[0] if repeats else ('', 0)
    in_biggest = [candidates[i] for i, place in zip(with_currency, places) if place == biggest_place]
    best_top = best_row[name['top']]
    return [
        len(candidates), len(with_currency), scores[best], scores[best] - scores[order[1]] if len(order) > 1 else 10.0,
        sum(scores[i] > scores[best] - 1.0 for i in order), best_font, best_row[name['font_vs_median']], best_row[name['top']],
        best_row[name['same_font_with_currency']], len(set(at_best_font)), best_row[name['has_currency']], best_row[name['is_price_group']],
        best_row[name['centre_x']], max(rows_of_prices.values()) if rows_of_prices else 0, max(sizes.values()) if sizes else 0,
        best_row[name['same_place_with_currency']], biggest_repeat, biggest_repeat / len(with_currency) if with_currency else 0.0,
        len({c.get('text') for c in in_biggest}), sum(c.get('top', 0) <= best_top for c in in_biggest),
        sum(r[name['price_shape']] for r in rows), len({candidates[i].get('text') for i in with_currency}),
    ]


def how_far_ahead(scores):
    """0 to 1: how far the best candidate of a page is ahead of the others, 1.0 when it is the only one that counts"""
    top = max(scores)
    return 1.0 / sum(math.exp(min(score - top, 0.0)) for score in scores)


def confidence_at(score, curve):
    """The share of first picks that were right at this score, on sites the models had not seen: curve is
    [[score, share], ...] going up, as train.py measured it"""
    if not curve:
        return score
    if score <= curve[0][0]:
        return curve[0][1]
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if score <= x1:
            return y0 + (y1 - y0) * (score - x0) / (x1 - x0) if x1 > x0 else y1
    return curve[-1][1]
