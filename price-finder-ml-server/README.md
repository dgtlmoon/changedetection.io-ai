# The price finder: which element of a page is the price

The container that the [changedetection.io-price-finder-ML](../) plugin asks. It is sent the element data that
changedetection.io scraped from a page and answers which element is the price, see the [README one folder up](../README.md)
for what it is for and how well it does.

## Run it

```bash
docker build -t price-finder-ml .
docker run -d --name price-finder -p 5005:5005 price-finder-ml
```

Open http://localhost:5005/ for the dashboard: requests a minute and an hour, requests in flight, response times and
what was answered.

| Setting | |
|---|---|
| `WORKERS` | Processes that answer, default 1. One answers hundreds of pages a second on one core, raise it to use more cores. Each has its own copy of the models and its own dashboard numbers. |
| `LISTING_THRESHOLD` | From which `listingScore` a page is called a listing page. Default: what training chose, see `models/info.json`. Higher: fewer product pages are refused, more listing pages get a price. |
| `LOW_CONFIDENCE_BELOW` | Below which `score` an answer is marked `lowConfidence`. Default: what training chose, the least sure tenth of the product pages. |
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
  "confidence": 0.977,
  "lowConfidence": false,
  "was_price": 1899.0,
  "was_text": "$1,899.00",
  "was_xpath": "//*[@id=\"old-price\"]",
  "discount_percent": 13.2,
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
| `confidence` | 0 to 1, how often the first pick was the price at this score, measured on sites the models had not seen |
| `lowConfidence` | `true` when the score is below `LOW_CONFIDENCE_BELOW`, and always when the pick has no currency next to it, says two amounts (a range) or is far down the page (`LOW_CONFIDENCE_FURTHER_DOWN_THAN`, 1100px): there is an answer, but about one in six of these is not the price. Check it another way, or do not use it |
| `was_price`, `was_text`, `was_xpath` | The price it was: a higher price with a line through it next to the answer. `null` when there is none. `clean_price` stays the price to pay now |
| `discount_percent` | How much lower the price is than the price it was |
| `idx` | Its place in `size_pos` |
| `isListingPage` | The page shows many products. There is no price then: `xpath`, `text` and `idx` are `null` |
| `listingScore` | 0 to 1, what `isListingPage` is decided on |
| `candidates` | How many elements of the page could have been a price |

When nothing on the page could be a price, `xpath` is `null` and `isListingPage` is `false`.

It needs the element data of changedetection.io with the text features (`text`, `textWidth`, `fontSize`, `isPriceGroup`,
`strike` and the others), see [changedetection.io#5048](https://github.com/dgtlmoon/changedetection.io/pull/5048).

## Train it again

```bash
pip install -r requirements-train.txt
pip install --no-deps changedetection.io
./train.py /path/to/pages            # says how well it does and writes models/
./train.py /path/to/pages --test-only
python -m pytest ../tests/server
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
