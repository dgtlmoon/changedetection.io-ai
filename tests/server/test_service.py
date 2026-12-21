import gzip
import json
import zlib

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def element(xpath, text, top, left, font, currency=True, **more):
    e = {'xpath': xpath, 'text': text, 'top': top, 'left': left, 'width': int(len(text) * font * 0.6), 'height': int(font * 1.2),
         'fontSize': f'{font}px', 'textLength': len(text), 'hasDigit': True, 'hasDigitCurrency': currency,
         'pcNumerical': round(100 * sum(c.isdigit() for c in text) / len(text)), 'textWidth': int(len(text) * font * 0.6), 'textHeight': font}
    e.update(more)
    return e


def product_page():
    """One product: a big price next to the picture, small numbers around it, smaller prices of other products below"""
    return [
        {'xpath': '//header', 'top': 0, 'left': 0, 'width': 1280, 'height': 90, 'fontSize': '14px', 'textLength': 0, 'hasDigit': False},
        element('//*[@id="rating"]', '4.5', 300, 760, 13, currency=False),
        element('//*[@id="reviews"]', '(128)', 300, 800, 13, currency=False),
        element('//*[@id="price"]', '$1,649.00', 360, 760, 32),
        element('//*[@id="was"]', '$1,899.00', 368, 940, 14),
        element('//*[@id="sku"]', '10004500123', 470, 760, 12, currency=False),
        element('//*[@id="delivery"]', '$9.95', 520, 760, 13),
        element('//*[@id="related-1"]', '$24.99', 1350, 60, 15),
        element('//*[@id="related-2"]', '$31.50', 1350, 360, 15),
        element('//*[@id="related-3"]', '$18.00', 1350, 660, 15),
        {'xpath': '//footer', 'top': 4000, 'left': 0, 'width': 1280, 'height': 300},
    ]


def split_price_page():
    """The price is built out of three elements: the pieces are in the list, and the element that holds all of it"""
    page = [e for e in product_page() if e['xpath'] != '//*[@id="price"]']
    page += [
        element('//*[@id="price"]/span[2]', '39', 360, 775, 32, currency=False, inPriceGroup=True),
        element('//*[@id="price"]/span[3]', '99', 360, 815, 14, currency=False, inPriceGroup=True),
        element('//*[@id="price"]', '$39.99', 360, 760, 32, isPriceGroup=True),
    ]
    return page


def listing_page():
    """A grid of products, every one with its price in the same size"""
    page = [element('//*[@id="count"]', '248 products', 160, 40, 14, currency=False)]
    for row in range(4):
        for column in range(4):
            n = row * 4 + column
            page.append(element(f'//li[{n + 1}]//span[@class="price"]', f'${19 + n * 7}.99', 420 + row * 380, 40 + column * 310, 18))
            page.append(element(f'//li[{n + 1}]//span[@class="reviews"]', f'({12 + n * 3})', 450 + row * 380, 40 + column * 310, 12, currency=False))
    return page


def post(elements, **kwargs):
    return client.post('/price-element', json={'size_pos': elements, 'browser_width': 1280}, **kwargs)


def test_the_price_of_a_product_page():
    page = product_page()
    answer = post(page).json()

    assert answer['isListingPage'] is False
    assert answer['xpath'] == '//*[@id="price"]'
    assert answer['text'] == '$1,649.00'
    assert answer['clean_price'] == 1649.0 and answer['currency'] == '$'
    assert page[answer['idx']]['xpath'] == answer['xpath'], 'idx is the place in the list that was sent'
    assert 0 < answer['score'] <= 1
    assert answer['lowConfidence'] is False and 0.9 < answer['confidence'] <= 1, 'One price that stands out: it is sure of it'


def test_a_split_price_is_the_element_that_holds_all_of_it():
    answer = post(split_price_page()).json()

    assert answer['xpath'] == '//*[@id="price"]', 'Not one of the pieces "39" or "99"'
    assert answer['text'] == '$39.99', 'The text is the whole price as the page shows it'


def test_a_listing_page_has_no_price():
    answer = post(listing_page()).json()

    assert answer['isListingPage'] is True
    assert answer['xpath'] is None and answer['text'] is None and answer['idx'] is None


def test_a_product_page_is_not_a_listing_page_and_the_other_way_around():
    assert post(product_page()).json()['listingScore'] < post(listing_page()).json()['listingScore']
    assert post(split_price_page()).json()['isListingPage'] is False


def test_nothing_that_could_be_a_price():
    answer = post([{'xpath': '//p', 'top': 300, 'left': 10, 'width': 400, 'height': 20, 'textLength': 11, 'hasDigit': False}]).json()

    assert answer == {'xpath': None, 'text': None, 'clean_price': None, 'currency': None, 'score': 0.0, 'confidence': 0.0, 'lowConfidence': False,
                      'was_price': None, 'was_text': None, 'was_xpath': None, 'discount_percent': None,
                      'idx': None, 'isListingPage': False, 'listingScore': 0.0, 'candidates': 0}


@pytest.mark.parametrize('pack, encoding', [(zlib.compress, 'deflate'), (gzip.compress, 'gzip'), (zlib.compress, None)])
def test_a_compressed_body(pack, encoding):
    """elements.deflate of changedetection.io is zlib, it can be sent as it is on disk, with or without the header"""
    body = pack(json.dumps({'size_pos': product_page(), 'browser_width': 1280}).encode())
    answer = client.post('/price-element', content=body, headers={'Content-Encoding': encoding} if encoding else {})

    assert answer.status_code == 200
    assert answer.json()['text'] == '$1,649.00'


def test_the_list_itself_as_the_body():
    assert client.post('/price-element', json=product_page()).json()['text'] == '$1,649.00'


@pytest.mark.parametrize('body', [b'not json', b'{"size_pos": "nope"}', b'\x78\x9cbroken'])
def test_a_bad_request(body):
    assert client.post('/price-element', content=body).status_code == 400


def test_the_dashboard_and_its_numbers():
    before = client.get('/stats').json()
    post(product_page())
    post(listing_page())
    after = client.get('/stats').json()

    assert after['requests'] == before['requests'] + 2
    assert after['answered'] == before['answered'] + 1
    assert after['listing_pages'] == before['listing_pages'] + 1
    assert after['ms_median'] is not None
    assert 'Price element' in client.get('/').text
    assert client.get('/health').json() == {'ok': True}


@pytest.mark.parametrize('text, amount, currency', [('$22.332,12', 22332.12, '$'), ('$100.10', 100.10, '$'), ('1.299,00 €', 1299.0, '€'),
                                                    ('₹1,29,999', 129999.0, '₹'), ('1199.00DKK', 1199.0, 'DKK'), ('899,00 zł', 899.0, 'zł'),
                                                    ('Add to cart', None, None)])
def test_the_price_as_a_number(text, amount, currency):
    from app.model import clean_price
    assert clean_price(text) == {'clean_price': amount, 'currency': currency}


def test_two_prices_that_look_the_same_are_low_confidence():
    """Nothing tells the two apart: there is an answer, and it says that it may well be the other one"""
    page = [e for e in product_page() if e['xpath'] not in ('//*[@id="price"]', '//*[@id="was"]')]
    page += [element('//*[@id="price-a"]', '$1,649.00', 360, 760, 24), element('//*[@id="price-b"]', '$1,549.00', 360, 900, 24)]
    answer = post(page).json()

    assert answer['text'] in ('$1,649.00', '$1,549.00')
    assert answer['lowConfidence'] is True
    assert answer['confidence'] < post(product_page()).json()['confidence']


def test_confidence_follows_the_measured_curve():
    from app.features import confidence_at
    curve = [[0.4, 0.7], [0.8, 0.9], [1.0, 0.99]]

    assert confidence_at(0.1, curve) == 0.7
    assert confidence_at(0.6, curve) == pytest.approx(0.8)
    assert confidence_at(1.0, curve) == 0.99
    assert confidence_at(0.5, []) == 0.5


def test_a_number_without_a_currency_is_never_a_sure_answer():
    """The price was not in the elements and a number is all there is: it may be the price, it is marked as unsure"""
    page = [e for e in product_page() if e['xpath'] not in ('//*[@id="price"]', '//*[@id="was"]')] + [element('//*[@id="bare"]', '1649', 360, 760, 24)]
    answer = post(page).json()

    assert answer['text'] == '1649' and answer['lowConfidence'] is True


def test_an_item_number_is_not_returned_as_the_price():
    page = [e for e in product_page() if e['xpath'] not in ('//*[@id="price"]', '//*[@id="was"]')] + [element('//*[@id="item"]', '1872236', 360, 760, 24)]
    answer = post(page).json()

    assert answer['text'] != '1872236' and answer['clean_price'] != 1872236


def test_a_price_far_down_the_page_is_never_a_sure_answer():
    """A page that is sold out shows no price of its own, the only price on it is of another product further down"""
    answer = post([element('//*[@id="other"]', '$103.99', 1310, 300, 16)]).json()

    assert answer['text'] == '$103.99' and answer['lowConfidence'] is True
    assert post([element('//*[@id="price"]', '$103.99', 400, 700, 24)]).json()['lowConfidence'] is False, 'The same price where a price is'


def test_the_price_it_was_comes_with_the_answer():
    """On offer: the old price with a line through it next to the price. That is what a watcher of prices waits for."""
    page = [e for e in product_page() if e['xpath'] != '//*[@id="was"]'] + [element('//*[@id="old"]', '$1,899.00', 368, 940, 14, strike=True)]
    answer = post(page).json()

    assert answer['text'] == '$1,649.00'
    assert (answer['was_price'], answer['was_text'], answer['was_xpath']) == (1899.0, '$1,899.00', '//*[@id="old"]')
    assert answer['discount_percent'] == 13.2


def test_no_price_it_was_without_a_struck_price_next_to_it():
    assert post(product_page()).json()['was_price'] is None, 'A second price that is not struck is not the price it was'
    far = product_page() + [element('//*[@id="old"]', '$1,899.00', 1200, 200, 14, strike=True)]
    assert post(far).json()['was_price'] is None, 'A struck price far away belongs to another product'
    lower = product_page() + [element('//*[@id="old"]', '$99.00', 368, 940, 14, strike=True)]
    assert post(lower).json()['was_price'] is None, 'A struck price that is lower is not what it cost before'


def test_a_range_of_prices_is_never_a_sure_answer():
    answer = post([element('//*[@id="range"]', '$123.00 – $615.00', 444, 700, 24)]).json()

    assert answer['text'] == '$123.00 – $615.00' and answer['lowConfidence'] is True
