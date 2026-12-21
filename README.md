# AI / Machine Learning Helper for Changedetection.io

# NOTE: [Not to be confused with the built-in 'Bring Your Own Key' support for Ai/LLM that already exists in changedetection.io](https://changedetection.io/tutorial/ai-summary-and-change-detection-bring-your-own-key)

<img src="docs/AI-MachineLearning-scraper.jpg" alt="Ai Machine Learning scraper for changedetection.io product prices" title="Ai Machine Learning scraper for changedetection.io product prices" />

Licence: Used under the same dual-licencing as changedetection ( [Apache2.0](COMMERCIAL_LICENCE.md), [Commercial](COMMERCIAL_LICENCE.md) )

# Which element of a page is the price

**Problem solved**: a product page has no semantic data (LD-JSON product data etc) and you want the price of the product.

The price is the number that stands out on its page: its text size, where it is, its colour, whether a currency is
next to it, whether a line is drawn through it, and whether there are thirty more like it (then it is a listing page,
not the page of one product). changedetection.io scrapes that about every element of a page in the browser. This
service is sent that list and answers which element is the price.

It is a small container: no GPU, no TensorFlow, two gradient boosted tree models of half a megabyte that are loaded
once when it starts.

## Run it

```bash
docker build -t price-element .
docker run -d -p 5005:5005 price-element
```

Open http://localhost:5005/ for the dashboard: requests a minute and an hour, requests in flight, response times and
what was answered.

| Setting | |
|---|---|
| `WORKERS` | Processes that answer, default 1. One answers hundreds of pages a second on one core, raise it to use more cores. Each has its own copy of the models and its own dashboard numbers. |
| `LISTING_THRESHOLD` | From which `listingScore` a page is called a listing page. Default: what training chose, see `models/info.json`. Higher: fewer product pages are refused, more listing pages get a price. |
| `MODEL_DIR` | Where the models are, default `models/` |

## Ask it

`POST /price-element` with the element data of a page: `{"size_pos": [...], "browser_width": 1280}`, or the list
itself. The body may be compressed with zlib or gzip, so `elements.deflate` of a watch can be sent as it is on disk:

```bash
curl -s -X POST http://localhost:5005/price-element -H 'Content-Encoding: deflate' --data-binary @elements.deflate
```

```json
{
  "xpath": "//*[@id='price']",
  "text": "$1,649.00",
  "clean_price": 1649.0,
  "currency": "$",
  "score": 0.93,
  "idx": 273,
  "isListingPage": false,
  "listingScore": 0.002,
  "candidates": 9
}
```

| | |
|---|---|
| `xpath` | The element that shows the price, as it is named in the element data |
| `text` | The price as the page shows it. Use this and not the text at the xpath: for a price that the page builds out of several elements (`$` `39` `99`) it is already put together, `$39.99` |
| `clean_price`, `currency` | The same as a number, read by the function the restock processor of changedetection.io uses |
| `score` | 0 to 1, how far this element is ahead of the other candidates of the page |
| `idx` | Its place in `size_pos` |
| `isListingPage` | The page shows many products. There is no price then: `xpath`, `text` and `idx` are `null` |
| `listingScore` | 0 to 1, what `isListingPage` is decided on |
| `candidates` | How many elements of the page could have been a price |

When nothing on the page could be a price, `xpath` is `null` and `isListingPage` is `false`.

It needs the element data of changedetection.io with the text features (`text`, `textWidth`, `t_r`, `isPriceGroup`,
`strike` and the others), see [changedetection.io#5048](https://github.com/dgtlmoon/changedetection.io/pull/5048).

## How well it does

Trained on 1,580 pages of 1,212 sites in 22 countries: 960 pages of one product and 620 listing pages. The price of
every product page was known from another source, the structured data of the page, and never from this model.
Every number below is for pages of sites the model had not seen when it was trained (five rounds, each leaves the
pages of a fifth of the sites out).

| | Monitored product pages (428) | Product pages found by search (532) |
|---|---|---|
| The price is the first pick | 97.9% | 91.7% |
| Same, with "the biggest text with a number" as the rule | 87.9% | 77.4% |

| Listing pages | |
|---|---|
| Listing pages that are called one | 48.1% |
| Product pages that are wrongly called one | 2.0% |

The last two pull against each other and `LISTING_THRESHOLD` moves both. The default refuses few product pages:
a refused product page gets no price at all, a listing page that is not refused gets the most price-like of its
prices. With 5% of the product pages lost 83% of the listing pages are caught, with 10% lost 99%.

Where the first pick differs from the known price it is most often a page that shows two prices, one for members or
on sale and one without: which of the two is "the" price is not always clear, and in about half of all misses the
known price is the second pick.

## How fast it is

One worker, one core of an `Intel(R) Core(TM) Ultra 7 255H`, bodies of real pages compressed with zlib:

| | |
|---|---|
| Answering a page, inside the service | median 0.7 ms, 95th percentile 2.1 ms |
| Requests a second, 32 clients on the same machine | 940 |
| Memory | 75 MB |
| Image | 390 MB |

## Train it again

```bash
pip install -r requirements-train.txt
pip install --no-deps changedetection.io
./train.py /path/to/pages            # says how well it does and writes models/
./train.py /path/to/pages --test-only
python -m pytest tests
```

A page is a `.json` or `.json.gz` file:

```json
{"url": "...", "site": "example.com", "elements": {"size_pos": [...], "browser_width": 1280}, "prices": [39.99], "customer": false}
```

- `elements` is what the element scraper of changedetection.io returns for the page.
- `prices` are the prices the page is known to show, from a source that is not this model. Empty for a page that is
  known to be a listing page.
- `site` keeps the pages of one site together: a site is either trained on or tested on, never both.

The label is made by `train.py`: the candidate whose text is one of `prices` is the price. A product page whose known
price no candidate shows is left out, its label can not be trusted. What matters is how many different sites there
are, not how many pages: a hundred pages of one shop teach it one layout.

### Nerdy stuff

- `app/helpers.py` which elements are candidates: a number, of a reasonable size, in the upper part of the page
- `app/features.py` what the models are given, all of it relative to the other candidates of the same page
- `models/price_element.txt` ranks the candidates of one page (LightGBM, lambdarank)
- `models/listing_page.txt` says from that ranking and from how the prices repeat whether it is a listing page
- `app/main.py` the service and `app/dashboard.html` its dashboard
