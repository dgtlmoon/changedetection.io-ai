"""What changedetection.io loads: one hook."""
from changedetectionio.plugin_api import hookimpl

from . import client, config


# tryfirst: an answer from here costs a millisecond and nothing else. A plugin that asks a language model for the
# price comes after this one and is only asked when this one has no sure answer.
@hookimpl(tryfirst=True)
def get_itemprop_availability_override(content, fetcher_name, fetcher_instance, url):
    """The price of a product page that has no product data in it, from how its elements look.

    Only for a check that was fetched with a browser: that is where the element data is from."""
    if not config.is_configured():
        return None
    xpath_data = getattr(fetcher_instance, 'xpath_data', None)
    if not xpath_data:
        return None
    return client.price_for(xpath_data)
