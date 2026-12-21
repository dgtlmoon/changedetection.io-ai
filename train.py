#!/usr/bin/env python3
"""Train the price element models from scraped pages, and say how well they do on sites they have not seen.

    train.py <directory of pages> [--out models] [--test-only]

A page is a .json or .json.gz file:
    {"url": ..., "site": ..., "elements": {"size_pos": [...]}, "prices": [39.99], "customer": false}
`elements` is what the element scraper of changedetection.io returns. `prices` are the prices the page is known
to show (from its structured data, or any other source that is not this model); empty when the page is known not
to be the page of one product. The label is made here: a candidate is the price when its text is one of `prices`.
A page whose known price is not shown by any candidate is left out, its label can not be trusted.
"""
import argparse
import glob
import gzip
import json
import os
import sys

import lightgbm as lgb
import numpy as np
from price_parser import Price

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.features import ELEMENT_FEATURES, PAGE_FEATURES, element_features, how_far_ahead, page_features  # noqa: E402
from app.helpers import get_filtered_elements  # noqa: E402

RANKER = dict(objective='lambdarank', n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10, colsample_bytree=0.8, verbose=-1)
PAGES = dict(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=15, colsample_bytree=0.8, verbose=-1)
# At most this share of the pages of one product may be called a listing page
MAX_PRODUCT_PAGES_LOST = 0.02
# A page without one product is an example of a listing page when it shows at least this many prices
MIN_PRICES_ON_A_LISTING = 3
# The first pick of this share of the product pages, the ones it is least sure of, is called low confidence
LOW_CONFIDENCE_SHARE = 0.10


def amount(text):
    try:
        return Price.fromstring(text).amount_float
    except Exception:
        return None


def load(directory):
    pages, skipped = [], 0
    for path in sorted(glob.glob(os.path.join(directory, '*.json')) + glob.glob(os.path.join(directory, '*.json.gz'))):
        with (gzip.open(path, 'rt') if path.endswith('.gz') else open(path)) as f:
            page = json.load(f)
        candidates = get_filtered_elements(((page.get('elements') or {}).get('size_pos')) or [])
        if not candidates:
            skipped += 1
            continue
        prices = {round(float(p), 2) for p in page.get('prices') or []}
        # A price with a line through it is the price it was, also when that is the one the page is known by
        labels = [int(a is not None and round(a, 2) in prices and not c.get('strike')) for c, a in ((c, amount(c['text'])) for c in candidates)]
        if prices and not any(labels):
            skipped += 1
            continue
        if not prices and sum(bool(c.get('hasDigitCurrency')) for c in candidates) < MIN_PRICES_ON_A_LISTING:
            # Not the page of one product, and hardly a price on it either: nothing to learn a listing page from
            skipped += 1
            continue
        rows = element_features(candidates, (page.get('elements') or {}).get('browser_width'))
        pages.append({'url': page.get('url'), 'site': page.get('site') or page.get('url'), 'customer': bool(page.get('customer')), 'product': bool(prices),
                      'candidates': candidates, 'X': np.array(rows, dtype=float), 'y': np.array(labels)})
    return pages, skipped


def fit_ranker(pages, seed=0):
    products = [p for p in pages if p['product']]
    return lgb.LGBMRanker(random_state=seed, **RANKER).fit(
        np.vstack([p['X'] for p in products]), np.concatenate([p['y'] for p in products]), group=[len(p['y']) for p in products])


def page_rows(ranker, pages):
    rows = []
    for p in pages:
        scores = ranker.predict(p['X']).tolist()
        rows.append(page_features(p['candidates'], p['X'].tolist(), scores))
    return np.array(rows, dtype=float)


def fit_page_model(ranker, pages, seed=0):
    y = np.array([int(not p['product']) for p in pages])
    return lgb.LGBMClassifier(random_state=seed, **PAGES).fit(page_rows(ranker, pages), y)


def folds_by_site(pages, k=5, seed=0):
    sites = sorted({p['site'] for p in pages})
    np.random.default_rng(seed).shuffle(sites)
    fold_of = {s: i % k for i, s in enumerate(sites)}
    for fold in range(k):
        yield [p for p in pages if fold_of[p['site']] != fold], [p for p in pages if fold_of[p['site']] == fold]


def evaluate(pages):
    """Every page is judged by models that were trained without any page of its site"""
    results = []
    for train, test in folds_by_site(pages):
        ranker = fit_ranker(train)
        page_model = fit_page_model(ranker, train)
        listing = page_model.predict_proba(page_rows(ranker, test))[:, 1]
        for p, chance in zip(test, listing):
            scores = ranker.predict(p['X'])
            best = int(np.argmax(scores))
            biggest = int(np.argmax(p['X'][:, 0] * 1000 - p['X'][:, 4] / 10))
            results.append({'product': p['product'], 'customer': p['customer'], 'right': bool(p['y'][best]), 'right_biggest_font': bool(p['y'][biggest]),
                            'listing_chance': float(chance), 'score': how_far_ahead(scores.tolist())})
    return results


def threshold_for(results):
    """The lowest threshold that calls no more than MAX_PRODUCT_PAGES_LOST of the product pages a listing page"""
    chances = sorted(r['listing_chance'] for r in results if r['product'])
    if not chances:
        return 0.5
    return float(max(0.5, chances[min(len(chances) - 1, int(len(chances) * (1 - MAX_PRODUCT_PAGES_LOST)))] + 1e-6))


def confidence_curve(results, bins=12):
    """[[score, share of first picks that were right], ...], going up: what a score is worth"""
    rows = sorted((r['score'], r['right']) for r in results if r['product'])
    if not rows:
        return []
    size = max(1, len(rows) // bins)
    groups = [rows[i:i + size] for i in range(0, len(rows), size)]
    if len(groups) > 1 and len(groups[-1]) < size / 2:
        groups[-2] += groups.pop()
    blocks = [[sum(s for s, _ in g) / len(g), sum(r for _, r in g), len(g)] for g in groups]
    # A higher score is never worth less: neighbours that say otherwise are taken together
    merged = []
    for score, right, n in blocks:
        merged.append([score * n, right, n])
        while len(merged) > 1 and merged[-2][1] / merged[-2][2] > merged[-1][1] / merged[-1][2]:
            a = merged.pop()
            merged[-1] = [merged[-1][0] + a[0], merged[-1][1] + a[1], merged[-1][2] + a[2]]
    # Never "certain": a share of 1.0 is what a few hundred pages happened to show
    return [[round(s / n, 4), min(0.99, round(right / n, 4))] for s, right, n in merged]


def low_confidence_below(results):
    scores = sorted(r['score'] for r in results if r['product'])
    return round(float(scores[int(len(scores) * LOW_CONFIDENCE_SHARE)]), 4) if scores else 0.0


def report(results, threshold):
    def pc(part, whole):
        return f"{100 * part / whole:5.1f}% ({part}/{whole})" if whole else '   n/a'

    out = {}
    for name, rows in (('all pages', results), ('customer pages', [r for r in results if r['customer']]), ('other pages', [r for r in results if not r['customer']])):
        products = [r for r in rows if r['product']]
        others = [r for r in rows if not r['product']]
        answered = [r for r in products if r['listing_chance'] < threshold]
        out[name] = {
            'product pages': len(products),
            'right price is the top pick': pc(sum(r['right'] for r in products), len(products)),
            'same, with the biggest font as the rule': pc(sum(r['right_biggest_font'] for r in products), len(products)),
            'product pages called a listing page': pc(len(products) - len(answered), len(products)),
            'right price, of those answered': pc(sum(r['right'] for r in answered), len(answered)),
            'pages without one product': len(others),
            'of those, called a listing page': pc(sum(r['listing_chance'] >= threshold for r in others), len(others)),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pages')
    parser.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models'))
    parser.add_argument('--test-only', action='store_true', help='Only say how well it does, write no model')
    args = parser.parse_args()

    pages, skipped = load(args.pages)
    n_products = sum(p['product'] for p in pages)
    print(f"{len(pages)} pages ({n_products} of one product, {len(pages) - n_products} without), {len({p['site'] for p in pages})} sites, {skipped} left out")
    results = evaluate(pages)
    threshold = threshold_for(results)
    summary = report(results, threshold)
    low_below = low_confidence_below(results)
    products = [r for r in results if r['product']]
    sure = [r for r in products if r['score'] >= low_below]
    unsure = [r for r in products if r['score'] < low_below]
    summary['confidence'] = {
        'low confidence is a score below': low_below,
        'right price, not low confidence': f"{100 * sum(r['right'] for r in sure) / max(1, len(sure)):5.1f}% ({sum(r['right'] for r in sure)}/{len(sure)})",
        'right price, low confidence': f"{100 * sum(r['right'] for r in unsure) / max(1, len(unsure)):5.1f}% ({sum(r['right'] for r in unsure)}/{len(unsure)})",
    }
    print(json.dumps(summary, indent=2))
    if args.test_only:
        return

    ranker = fit_ranker(pages)
    page_model = fit_page_model(ranker, pages)
    os.makedirs(args.out, exist_ok=True)
    ranker.booster_.save_model(os.path.join(args.out, 'price_element.txt'))
    page_model.booster_.save_model(os.path.join(args.out, 'listing_page.txt'))
    with open(os.path.join(args.out, 'info.json'), 'w') as f:
        json.dump({'element_features': ELEMENT_FEATURES, 'page_features': PAGE_FEATURES, 'listing_threshold': threshold,
                   'low_confidence_below': low_below, 'confidence_curve': confidence_curve(results),
                   'trained_on': {'pages': len(pages), 'product_pages': int(n_products), 'sites': len({p['site'] for p in pages})},
                   'on_unseen_sites': summary}, f, indent=2)
    print('written to', args.out)


if __name__ == '__main__':
    main()
