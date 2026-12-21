def get_filtered_elements(data):
    # Skip elements that are of no use, price information is always of a reasonable size
    elements = []
    import random
    for idx, element in enumerate(data):
        if not all(key in element for key in ['textWidth', 'textHeight', 't_r']):
            # Probably broken record.
            continue
        if not element.get('hasDigit'):
            # Don't bother at all if no number/digit was found.
            continue
        if element.get('inPriceGroup'):
            # One piece of a price that the page splits over several elements ("$", "39", "99"). The element that
            # holds the whole price is in the list too, marked isPriceGroup, with the text and size of the whole price.
            continue
        if element['textWidth'] < 10 or element['textWidth'] > 550 or element.get('textLength', 0) > 25:
            # Way too big
            continue
        if element['top'] > 1600 or element['top'] <= 100:
            # Likely off page or in some top menu or no use anyway
            continue

        # It's a string thats probably longer than "$3" but contains a very low % of numerical text
        if element.get('textLength', 0) > 3 and element.get('pcNumerical', 0) < 30:
            continue

        element.update({'original_idx': idx})
        elements.append(element)

    random.shuffle(elements)
    return elements
