import pytest

from app.features import could_be_a_price
from app.helpers import get_filtered_elements


def element(**changes):
    e = {'text': '$39.99', 'textWidth': 60, 'textHeight': 28, 'textLength': 6, 'hasDigit': True, 'pcNumerical': 67, 'top': 300, 'left': 600,
         't_r': 15, 't_g': 17, 't_b': 17}
    e.update(changes)
    return e


def test_pieces_of_a_split_price_are_left_out():
    """A price split over elements comes as the pieces ("39", "99") and the element that holds all of it.
    Only the whole price is a candidate, a piece is a number too and often the biggest text on the page."""
    scraped = [
        element(textLength=2, pcNumerical=100, textWidth=31, inPriceGroup=True),
        element(textLength=2, pcNumerical=100, textWidth=14, textHeight=13, inPriceGroup=True),
        element(isPriceGroup=True),
        element(top=500),
    ]
    kept = get_filtered_elements(scraped)

    assert sorted(e['original_idx'] for e in kept) == [2, 3]
    assert not any(e.get('inPriceGroup') for e in kept)


def test_elements_without_text_features_are_left_out():
    """Elements far down the page are listed without the text features, they are not candidates"""
    assert get_filtered_elements([{'top': 3000, 'left': 20, 'width': 40, 'height': 16}]) == []


@pytest.mark.parametrize('text', ['$39.99', '1.299,00 €', 'R 769', 'R198', 'EGP 7,505.00', '24,190,-', '1199', '1,649.00', '9.98', '£179.99 Incl. VAT',
                                  'Från 349,00 SEK', '89,000원', '₹1,29,999', '1199.00DKK', '2399.00元', 'S$599.00', '899,00 zł', '63.69 Kč'])
def test_what_could_be_a_price(text):
    assert could_be_a_price({'text': text})


@pytest.mark.parametrize('text', ['OIL124', '0884 22 40 60', '2250 Reviews', '(128)', '-20%', '9XL', 'MO2346-85', 'STM32F429ZGT6', '4,5/5', '10/10',
                                  'UK 10', '50 cm', '$0.00', '0,00 EUR', 'top 10', 'all 3', 'SKU # 1234567890', '8-14'])
def test_what_is_a_number_but_not_a_price(text):
    assert not could_be_a_price({'text': text})
