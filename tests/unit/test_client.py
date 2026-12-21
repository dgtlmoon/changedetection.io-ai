"""The plugin's call to the price finder, against a stand-in for the container. Without changedetection.io."""
import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from changedetectionio_price_finder_ml import client, config

FOUND = {'xpath': '//*[@id="price"]', 'text': '$1,649.00', 'clean_price': 1649.0, 'currency': '$', 'score': 0.97, 'confidence': 0.98, 'lowConfidence': False,
         'was_price': None, 'idx': 3, 'isListingPage': False, 'listingScore': 0.01, 'candidates': 4}
PAGE = {'size_pos': [{'xpath': f'//div[{i}]', 'text': f'${i}.00', 'top': 300 + i, 'left': 10, 'width': 80, 'height': 20} for i in range(60)], 'browser_width': 1280}


class Container:
    """Answers as it is told to, and keeps what it was sent"""

    def __init__(self):
        self.answers = []   # (status, body) one after the other, the last one is repeated
        self.requests = []
        container = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get('Content-Length') or 0))
                container.requests.append({'path': self.path, 'encoding': self.headers.get('Content-Encoding'), 'raw': raw})
                status, body = container.answers.pop(0) if len(container.answers) > 1 else container.answers[0]
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def container(monkeypatch):
    c = Container()
    c.answers = [(200, FOUND)]
    monkeypatch.setenv('PRICE_FINDER_URL', c.url)
    monkeypatch.setattr(client, 'RETRY_WAIT_SECONDS', 0.01)
    yield c
    c.server.shutdown()


def test_the_price_as_the_restock_processor_takes_it(container):
    assert client.price_for(PAGE) == {'price': 1649.0, 'currency': '$', 'availability': None}


def test_the_elements_are_sent_compressed_and_as_they_are(container):
    """The browser returns the elements as a JSON string: it is not parsed here only to be written again"""
    as_the_browser_returns_it = json.dumps(PAGE)
    client.price_for(as_the_browser_returns_it)

    sent = container.requests[0]
    assert sent['path'] == '/price-element' and sent['encoding'] == 'deflate'
    assert zlib.decompress(sent['raw']).decode() == as_the_browser_returns_it
    assert len(sent['raw']) < len(as_the_browser_returns_it) / 3


def test_a_small_page_is_not_compressed(container):
    client.price_for({'size_pos': []} | {'browser_width': 1280, 'x': [1]})
    assert container.requests[0]['encoding'] is None


@pytest.mark.parametrize('answer', [
    dict(FOUND, isListingPage=True, clean_price=None, xpath=None),
    dict(FOUND, clean_price=None, xpath=None, text=None),
    dict(FOUND, lowConfidence=True),
])
def test_no_price_from_a_listing_page_nothing_found_or_an_unsure_answer(container, answer):
    """None: whatever comes after this plugin gets to try"""
    container.answers = [(200, answer)]
    assert client.price_for(PAGE) is None


def test_an_unsure_answer_is_used_when_asked_for(container, monkeypatch):
    container.answers = [(200, dict(FOUND, lowConfidence=True))]
    monkeypatch.setenv('PRICE_FINDER_ACCEPT_LOW_CONFIDENCE', '1')
    assert client.price_for(PAGE)['price'] == 1649.0


def test_a_container_that_fails_is_asked_again(container):
    container.answers = [(503, {'error': 'starting'}), (502, b'bad gateway'), (200, FOUND)]
    assert client.price_for(PAGE)['price'] == 1649.0
    assert len(container.requests) == 3


def test_it_gives_up_after_the_retries_and_does_not_raise(container, monkeypatch):
    container.answers = [(503, {'error': 'down'})]
    monkeypatch.setenv('PRICE_FINDER_RETRIES', '1')
    assert client.price_for(PAGE) is None
    assert len(container.requests) == 2


def test_what_the_container_refuses_is_not_sent_again(container):
    container.answers = [(400, {'detail': 'not JSON'})]
    assert client.price_for(PAGE) is None
    assert len(container.requests) == 1


def test_a_container_that_is_not_there_is_no_price_and_no_error(monkeypatch):
    monkeypatch.setenv('PRICE_FINDER_URL', 'http://127.0.0.1:9')
    monkeypatch.setenv('PRICE_FINDER_RETRIES', '1')
    monkeypatch.setattr(client, 'RETRY_WAIT_SECONDS', 0.01)
    assert client.price_for(PAGE) is None


def test_a_slow_container_is_not_waited_for(container, monkeypatch):
    import time
    original = container.server.RequestHandlerClass.do_POST

    def slow(self):
        time.sleep(0.6)
        original(self)

    monkeypatch.setattr(container.server.RequestHandlerClass, 'do_POST', slow)
    monkeypatch.setenv('PRICE_FINDER_TIMEOUT', '0.2')
    monkeypatch.setenv('PRICE_FINDER_RETRIES', '0')
    started = time.time()
    assert client.price_for(PAGE) is None
    assert time.time() - started < 0.55


def test_nothing_is_asked_without_a_url_or_without_elements(container, monkeypatch):
    assert client.price_for(None) is None and client.price_for('') is None
    monkeypatch.delenv('PRICE_FINDER_URL')
    assert client.price_for(PAGE) is None
    assert container.requests == []


def test_settings_that_make_no_sense_fall_back_to_the_defaults(monkeypatch):
    monkeypatch.setenv('PRICE_FINDER_TIMEOUT', 'soon')
    monkeypatch.setenv('PRICE_FINDER_RETRIES', '-3')
    monkeypatch.setenv('PRICE_FINDER_URL', ' http://price-finder:5005/ ')
    assert config.timeout() == 3.0 and config.retries() == 0 and config.url() == 'http://price-finder:5005'
