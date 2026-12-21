"""The price of a product page for changedetection.io, found by how the page looks.

A page with no product data in it (no LD-JSON, no microdata) still shows its price. changedetection.io scrapes the
size, place and text of the elements of a page in the browser; this plugin sends that to the price finder, a small
container next to it (see price-finder-ml-server/), and hands the price it answers to the "Re-stock & Price" processor.

Set PRICE_FINDER_URL to where the container is. See the README.

    plugin.py    the hook, what changedetection.io loads
    client.py    the one call to the container, and what is done with its answer
    config.py    the environment variables
"""
__version__ = '0.0.1'
