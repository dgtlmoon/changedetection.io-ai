"""POST the element data of a page, get back which element shows the price.

    POST /price-element    {"size_pos": [...], "browser_width": 1280}   or the list itself
                           The body may be zlib or gzip compressed: elements.deflate of changedetection.io can be
                           sent as it is on disk.
    GET  /                 dashboard
    GET  /stats            the dashboard's numbers as JSON
    GET  /health
"""
import gzip
import json
import os
import time
import zlib

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from app import stats
from app.model import INFO, LISTING_THRESHOLD, PRICE_READ_BY, find_price_element

app = FastAPI(title='Price element', docs_url=None, redoc_url=None)
MAX_BODY = int(os.getenv('MAX_BODY_BYTES') or 20 * 1024 * 1024)


def _decode(body, encoding):
    encoding = (encoding or '').lower()
    if encoding == 'gzip' or body[:2] == b'\x1f\x8b':
        body = gzip.decompress(body)
    elif encoding == 'deflate' or body[:1] == b'\x78':
        # zlib, which is what "deflate" means over HTTP and what elements.deflate holds
        body = zlib.decompressobj().decompress(body, MAX_BODY)
    return json.loads(body)


def _bad(message, bytes_in=0):
    stats.record('bad_requests', bytes_in=bytes_in)
    return JSONResponse({'detail': message}, status_code=400)


@app.post('/price-element')
async def price_element(request: Request):
    stats.begin()
    try:
        body = await request.body()
    except Exception:
        stats.record('bad_requests')
        raise
    started = time.perf_counter()
    if len(body) > MAX_BODY:
        return _bad('Body too large', len(body))
    try:
        data = _decode(body, request.headers.get('content-encoding'))
    except (ValueError, zlib.error, OSError, EOFError):
        return _bad('The body is not JSON, or JSON compressed with zlib or gzip', len(body))

    size_pos = data.get('size_pos') if isinstance(data, dict) else data
    if not isinstance(size_pos, list):
        return _bad("Expected 'size_pos', the list of elements scraped by changedetection.io", len(body))

    # A page is a handful of rows and well under a millisecond: answered here, with the models this process loaded
    # once, not handed to a thread
    try:
        answer = find_price_element(size_pos, data.get('browser_width') if isinstance(data, dict) else None)
    except Exception:
        return _bad('The elements could not be read', len(body))
    outcome = 'listing_pages' if answer['isListingPage'] else 'answered' if answer['idx'] is not None else 'no_candidates'
    stats.record(outcome, (time.perf_counter() - started) * 1000, len(body), len(size_pos))
    return answer


@app.get('/health')
def health():
    return {'ok': True}


@app.get('/stats')
def get_stats():
    return dict(stats.snapshot(), pid=os.getpid(), listing_threshold=LISTING_THRESHOLD, model=INFO.get('trained_on'), price_read_by=PRICE_READ_BY)


with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboard.html'), encoding='utf-8') as f:
    DASHBOARD = f.read()


@app.get('/', response_class=HTMLResponse)
def dashboard():
    return DASHBOARD
