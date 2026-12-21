# AI / Machine Learning Helper for Changedetection.io

# NOTE: [Not to be confused with the built-in 'Bring Your Own Key' support for Ai/LLM that already exists in changedetection.io](https://changedetection.io/tutorial/ai-summary-and-change-detection-bring-your-own-key)

<img src="docs/AI-MachineLearning-scraper.jpg" alt="Ai Machine Learning scraper for changedetection.io product prices" title="Ai Machine Learning scraper for changedetection.io product prices" />

Licence: Used under the same dual-licencing as changedetection ( [Apache2.0](COMMERCIAL_LICENCE.md), [Commercial](COMMERCIAL_LICENCE.md) )

# Which element of a page is the price

**Problem solved**: a product page has no semantic data (LD-JSON product data etc) and you want the price of the product.

The price is the number that stands out on its page: its text size, where it is, whether a currency is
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

## How well it does

Trained on 2,602 pages of 1,733 sites in 22 countries: 1,974 pages of one product and 628 listing pages. The price of
every product page was known from another source, the structured data of the page, and never from this model.
Where that source and the model disagreed the page was looked at, and the price that the page shows was used.
Every number below is for pages of sites the model had not seen when it was trained (five rounds, each leaves the
pages of a fifth of the sites out).

| | Monitored product pages (1,450) | Product pages found by search (524) |
|---|---|---|
| The price is the first pick | 98.8% | 93.1% |
| Same, with "the biggest text with a number" as the rule | 92.2% | 81.1% |

| Listing pages | |
|---|---|
| Listing pages that are called one | 75.3% |
| Product pages that are wrongly called one | 2.0% |

The last two pull against each other and `LISTING_THRESHOLD` moves both. The default refuses few product pages:
a refused product page gets no price at all, a listing page that is not refused gets the most price-like of its
prices.

| How sure it is | Share of the product pages | The price is the first pick |
|---|---|---|
| Not `lowConfidence` | 90% | 98.8% |
| `lowConfidence` | 10% | 83.8% |

Only a text that could be a price is a candidate: an amount with a currency next to it, or nothing but a number.
Item numbers (five or more digits in a row with no currency), product codes, phone numbers, review counts, sizes, percentages and an empty basket's "0.00" are never picked.

Where a page shows a price with and without tax, or for one and for many, the price to find is the one the page
shows most prominently: it is the one to watch for a change.

Where the first pick differs from the known price it is most often a page that shows two prices, one for members or
on sale and one without: which of the two is "the" price is not always clear, and in about half of all misses the
known price is the second pick.

## Discounts and struck-through prices, next to Firecrawl

The prices this was trained against came from Firecrawl's product extraction. Where the two disagreed, the page was
opened and read by a person, and on those pages it was mostly Firecrawl that had the wrong one:

| 28 product pages where the two disagreed, price read off the page by a person | |
|---|---|
| This model had that price | 23 |
| Firecrawl had that price | 9 |

What Firecrawl returned instead on those pages: the old price with a line through it and not the one to pay now, the
price of another variant or pack size, the price in another currency, a price with tax where the page shows it
without, and on sold out pages a price that the page no longer shows. This model looks at what is drawn: a line
through a price, by a tag, by a style or by a bar drawn over it, marks it as the price it was, and a struck price
is never the answer. In 2,022 pages 14 showed Firecrawl's price only with a line through it; on 12 of those this
model answered with the price that was not struck.

The struck price is not thrown away: it comes back as `was_price` with `discount_percent`, which is what somebody
who waits for an offer wants to know. Of 2,225 product pages 472 had one; where Firecrawl gave an original price too,
it was the same on 107 of 112.

These are small numbers from pages that were picked because the two disagreed, not a benchmark: on most pages the
two agree, and Firecrawl reads far more off a page than a price.

## How fast it is

Measured with one worker on one core of an `Intel(R) Core(TM) Ultra 7 255H`, no GPU, with the element data of 300
real pages, compressed with zlib as `elements.deflate` is.

| | |
|---|---|
| Finding the price in a page, the models alone | median 0.18 ms, 95th percentile 0.66 ms |
| A whole request inside the service: decompress, read the JSON, find the price | median 0.7 ms, 95th percentile 2.1 ms, 99th 2.8 ms |
| A request as one client sees it, over HTTP on the same machine | median 2.1 ms |
| Requests a second, 8 clients at once | 870 |
| Requests a second, 32 clients at once | 940 |
| Memory | 75 MB |
| Image | 390 MB |

Most of a request is HTTP and reading the JSON, not the models. One worker uses one core: `WORKERS=4` on four
cores answers about four times as many.

### Next to a language model

The same question can be put to a language model: here is the page, what is the price. That works, and
changedetection.io can do it. It is a different order of cost:

| | This service | A language model |
|---|---|---|
| Time for one page | 0.7 ms | about 0.5 to 5 seconds for a hosted model, by its size and how long the page is |
| Pages a second | 940 on one core | about 1 for each request that runs at once |
| What it reads | a few dozen numbers about the candidates of the page | the text of the page, 10,000 tokens and more for a product page |
| Cost of a page | none beyond the container | the tokens of the page, every check |
| Hardware | one CPU core, 75 MB | a GPU, or somebody else's |
| Says where the price is | yes, the xpath | no, only the value |

The times of the language model are what such calls usually take, they were not measured here. What was measured
on the same pages is a small extraction model of 300 million parameters that reads the text of the page: 26 to 110 ms
a page on a GPU and 0.3 to 1.9 seconds on a CPU, by how much of the page it is given, and it did not find the price
of the test page.

So: somewhere around a thousand times faster than a hosted language model, with no cost for a check. For a hosted
installation that checks hundreds of pages a second that is the difference between one small container and a
bill for every check.

What a language model is still good for is the page this service has no answer for: it says so (`xpath` is `null`,
or `isListingPage`), and only those pages need the slower way.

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
