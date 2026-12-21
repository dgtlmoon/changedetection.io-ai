# Price finder for changedetection.io: the deep dive

How it works, how to set it up, what it answers, how well it does and how it was measured. The short version is in
the [README](README.md); the container has [its own page](price-finder-ml-server/) with what to send it and how to
train it again.

## How it works

The price is the number that stands out on its page: its text size, where it is, whether a currency is next to it,
whether a line is drawn through it, and whether there are thirty more like it (then it is a listing page, not the
page of one product). changedetection.io scrapes that about every element of a page in the browser. Two parts use it:

| Part | Where | What it does |
|---|---|---|
| The plugin | this folder, `pip install changedetection.io-price-finder-ml` | Sends the element data of a check to the container and hands the price to the "Re-stock & Price" processor |
| The price finder | [`price-finder-ml-server/`](price-finder-ml-server/), a container | Answers which element is the price. No GPU: two gradient boosted tree models of half a megabyte, about a millisecond a page, with a dashboard |

## Set it up

1. Run the container, see [`price-finder-ml-server/`](price-finder-ml-server/):

```bash
docker build -t price-finder-ml price-finder-ml-server
docker run -d --name price-finder -p 5005:5005 price-finder-ml
```

2. Install the plugin where changedetection.io is installed and tell it where the container is:

```bash
pip install changedetection.io-price-finder-ml
export PRICE_FINDER_URL=http://price-finder:5005
```

A watch that uses the "Re-stock & Price detection" processor and is fetched with a browser (Playwright or Puppeteer)
now gets its price from the price finder when the page has no product data of its own.

| Environment variable | |
|---|---|
| `PRICE_FINDER_URL` | Where the container is, for example `http://price-finder:5005`. Without it the plugin does nothing. |
| `PRICE_FINDER_TIMEOUT` | Seconds to wait for an answer. Default 3. |
| `PRICE_FINDER_RETRIES` | How often a call that got no answer (not reachable, timed out, a 5xx) is tried again. Default 2. |
| `PRICE_FINDER_ACCEPT_LOW_CONFIDENCE` | Set to `1` to also use a price that the container marks as `lowConfidence`. |

## When it has no answer

The plugin gives no price, and changedetection.io goes on to whatever comes next (for example a plugin that asks a
language model), when:

- the container says the page is a listing page, or found nothing that could be a price,
- the answer is marked `lowConfidence` (unless `PRICE_FINDER_ACCEPT_LOW_CONFIDENCE` is set),
- the container cannot be reached or does not answer in time. That is never a reason for a check to fail.

It needs the element data of changedetection.io with the text features, see
[changedetection.io#5048](https://github.com/dgtlmoon/changedetection.io/pull/5048).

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

Its answers were compared with Firecrawl's product extraction on a couple of thousand product pages. Where the two
disagreed, the page was opened and read by a person, and on those pages it was mostly Firecrawl that had the wrong one:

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

## Tests

```bash
pip install -r price-finder-ml-server/requirements-train.txt requests loguru pytest
pip install --no-deps changedetection.io
python -m pytest tests
```

`tests/unit` is the plugin against a stand-in for the container, `tests/server` is the container, `tests/app` is the
hook as changedetection.io calls it.
