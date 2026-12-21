"""The one call to the price finder container, and what is done with its answer.

Nothing here raises: a container that is down or slow means there is no price from this plugin for this check, and
changedetection.io goes on with what it has. It is never a reason for a check to fail.
"""
import json
import time
import zlib

import requests
from loguru import logger

from . import config

# The elements of a page are a few hundred KB of JSON that compress to a tenth
COMPRESS_FROM_BYTES = 1024
# Between two tries, the second wait is twice the first
RETRY_WAIT_SECONDS = 0.2

_session = None


def session():
    """One connection pool for every check, the container is called for many pages a second"""
    global _session
    if _session is None:
        _session = requests.Session()
    return _session


def _body(xpath_data):
    """What the element scraper returned, as it is: a JSON string from the browser, or the same already parsed"""
    if isinstance(xpath_data, bytes):
        return xpath_data
    if isinstance(xpath_data, str):
        return xpath_data.encode('utf-8')
    return json.dumps(xpath_data).encode('utf-8')


def ask(xpath_data):
    """The answer of the container as a dict, or None when there was none"""
    if not config.is_configured() or not xpath_data:
        return None
    body = _body(xpath_data)
    headers = {'Content-Type': 'application/json'}
    if len(body) >= COMPRESS_FROM_BYTES:
        body = zlib.compress(body, 1)
        headers['Content-Encoding'] = 'deflate'

    tries = config.retries() + 1
    for attempt in range(tries):
        problem = None
        try:
            reply = session().post(f'{config.url()}/price-element', data=body, headers=headers, timeout=config.timeout())
            if reply.status_code < 500:
                if reply.status_code != 200:
                    # The container did not take what was sent: the same again gets the same
                    logger.warning(f'Price finder: HTTP {reply.status_code}, {reply.text[:200]}')
                    return None
                return reply.json()
            problem = f'HTTP {reply.status_code}'
        except (requests.RequestException, ValueError) as e:
            problem = f'{type(e).__name__}: {e}'
        if attempt + 1 < tries:
            time.sleep(RETRY_WAIT_SECONDS * (2 ** attempt))
        else:
            logger.warning(f'Price finder: no answer after {tries} tries, {problem}')
    return None


def usable(answer):
    """Is this an answer to take the price from? Not a listing page, not "nothing found", and sure enough"""
    if not answer or answer.get('isListingPage') or answer.get('clean_price') is None:
        return False
    return not answer.get('lowConfidence') or config.accept_low_confidence()


def price_for(xpath_data):
    """{'price': 1649.0, 'currency': '$', 'availability': None} as the restock processor takes it, or None.

    availability is not something this finds: None leaves that to changedetection.io, which reads it off the page."""
    answer = ask(xpath_data)
    if not usable(answer):
        return None
    return {'price': float(answer['clean_price']), 'currency': answer.get('currency'), 'availability': None}
