from app.features import could_be_a_price


def get_filtered_elements(data):
    """The scraped elements that could be the price: a number, of a reasonable size, in the upper part of the page.
    Every one gets 'original_idx', its place in the scraped list."""
    elements = []
    for idx, element in enumerate(data):
        if not isinstance(element, dict):
            continue
        if not all(key in element for key in ['textWidth', 'textHeight', 't_r']):
            # No text features: far down the page, hidden, or text without a digit
            continue
        if not element.get('hasDigit') or not element.get('text'):
            continue
        if element.get('inPriceGroup'):
            # One piece of a price that the page splits over several elements ("$", "39", "99"). The element that
            # holds the whole price is in the list too, marked isPriceGroup, with the text and size of the whole price.
            continue
        if element['textWidth'] < 10 or element['textWidth'] > 550 or element.get('textLength', 0) > 25:
            continue
        if element['top'] > 1600 or element['top'] <= 100:
            # Far down, or in the menu at the top
            continue
        # A currency next to an amount, or nothing but a number: not a product code, a phone number, "(128)" or "-20%"
        if not could_be_a_price(element):
            continue

        element = dict(element)
        element['original_idx'] = idx
        elements.append(element)

    return elements
