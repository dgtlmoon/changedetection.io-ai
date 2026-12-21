"""The hook as changedetection.io calls it. Needs changedetection.io installed, skipped without it."""
import pytest

pytest.importorskip('changedetectionio.plugin_api')

from changedetectionio_price_finder_ml import client, plugin  # noqa: E402


class Fetcher:
    def __init__(self, xpath_data):
        self.xpath_data = xpath_data


def test_the_hook_hands_the_element_data_of_the_fetcher_to_the_client(monkeypatch):
    monkeypatch.setenv('PRICE_FINDER_URL', 'http://price-finder:5005')
    seen = []
    monkeypatch.setattr(client, 'price_for', lambda data: seen.append(data) or {'price': 9.5, 'currency': '€', 'availability': None})

    answer = plugin.get_itemprop_availability_override(content='<html>', fetcher_name='html_webdriver', fetcher_instance=Fetcher('{"size_pos": []}'), url='https://example.com/p/1')

    assert answer == {'price': 9.5, 'currency': '€', 'availability': None} and seen == ['{"size_pos": []}']


def test_no_answer_for_a_check_that_was_not_fetched_with_a_browser(monkeypatch):
    monkeypatch.setenv('PRICE_FINDER_URL', 'http://price-finder:5005')
    monkeypatch.setattr(client, 'price_for', lambda data: pytest.fail('there is nothing to send'))
    assert plugin.get_itemprop_availability_override(content='<html>', fetcher_name='html_requests', fetcher_instance=Fetcher(None), url='https://example.com/p/1') is None


def test_the_plugin_is_what_changedetection_loads():
    from importlib.metadata import entry_points
    names = {e.name: e.value for e in entry_points(group='changedetectionio')}
    if 'price_finder_ml' not in names:
        pytest.skip('the plugin is not installed, only on the path')
    assert names['price_finder_ml'] == 'changedetectionio_price_finder_ml.plugin'
