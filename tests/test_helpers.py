import importlib.util
import os

# Loaded by path: importing the "app" package starts the web app and loads the model
_spec = importlib.util.spec_from_file_location('helpers', os.path.join(os.path.dirname(__file__), '..', 'app', 'helpers.py'))
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
get_filtered_elements = _helpers.get_filtered_elements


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
