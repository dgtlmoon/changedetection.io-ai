"""Everything the plugin can be told, all of it from environment variables. Read each time, so tests can change them."""
import os

# name, what it is for, required
ENV_VARS = (
    ('PRICE_FINDER_URL', 'Where the price finder container is, for example http://price-finder:5005. Without it the plugin does nothing.', True),
    ('PRICE_FINDER_TIMEOUT', 'Seconds to wait for an answer. Default 3: the container answers in milliseconds, a check never waits long for it.', False),
    ('PRICE_FINDER_RETRIES', 'How often a call that got no answer (not reachable, timed out, a 5xx) is tried again. Default 2.', False),
    ('PRICE_FINDER_ACCEPT_LOW_CONFIDENCE', 'Set to 1 to also use a price that the container marks as lowConfidence. Default: such a price is '
                                           'left to whatever comes next, for example a language model.', False),
)


def url():
    return (os.getenv('PRICE_FINDER_URL') or '').strip().rstrip('/')


def is_configured():
    return bool(url())


def _number(name, default, lowest, highest, kind=float):
    try:
        value = kind((os.getenv(name) or '').strip())
    except ValueError:
        return default
    return min(max(value, lowest), highest)


def timeout():
    return _number('PRICE_FINDER_TIMEOUT', 3.0, 0.1, 60.0)


def retries():
    return _number('PRICE_FINDER_RETRIES', 2, 0, 10, int)


def accept_low_confidence():
    return (os.getenv('PRICE_FINDER_ACCEPT_LOW_CONFIDENCE') or '').strip().lower() in ('1', 'true', 'yes', 'on')
