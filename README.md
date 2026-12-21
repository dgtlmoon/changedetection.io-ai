# Price finder for changedetection.io

<img src="https://raw.githubusercontent.com/dgtlmoon/changedetection.io-price-finder-ML/master/docs/AI-MachineLearning-scraper.jpg" alt="Ai Machine Learning scraper for changedetection.io product prices" title="Ai Machine Learning scraper for changedetection.io product prices" />

Many shops show a price that only a person can find: there is nothing in the page that says "this is the price"
to a program. This add-on for [changedetection.io](https://changedetection.io) finds it the way you would, by looking:
the price is the number that stands out, near the top, with a currency next to it.

So you can watch the price of nearly any product page, and be told when it drops or goes on offer.

## What it does

- **Finds the price** of a product on pages that carry no product data of their own.
- **Knows an offer when it sees one.** A price with a line through it is the old price: you get the price to pay now,
  the price it was, and how much less that is.
- **Says when it is not sure.** A doubtful answer is marked as such and can be left to something else, instead of
  a wrong price ending up in your history.
- **Leaves listing pages alone.** A page with thirty products has no one price, and gets none.
- **Stays in your network.** No language model is asked and nothing about the page is sent to anybody.

## How fast it is

About **a millisecond a page**, on an ordinary CPU, with no graphics card. One small container answers several
hundred pages a second. A language model asked the same question takes seconds and costs money each time: this is
on the order of a thousand times faster, and free to run.

## How good it is

On product pages of shops it had never seen, the price it picked first was the right one for **97 of 100** pages,
and for 99 of 100 of the pages our users monitor.

## Where it beats Firecrawl

We compared its answers with [Firecrawl](https://www.firecrawl.dev)'s product extraction, which is very good, on a
couple of thousand product pages. Where the two disagreed we opened the page and read the price ourselves, 28 pages so far:

| | Had the price a person reads off the page |
|---|---|
| Price finder | 23 of 28 |
| Firecrawl | 9 of 28 |

It is ahead where a page shows more than one price: on **offers**, where Firecrawl sometimes returned the old price
with the line through it, and on pages with several variants, currencies or a price with and without tax. Those 28
pages were picked because the two disagreed, so this is not a benchmark: on most pages the two agree, and Firecrawl
reads far more off a page than a price.

## Use it

<img src="https://raw.githubusercontent.com/dgtlmoon/changedetection.io-price-finder-ML/master/docs/how-it-fits-together.svg" alt="changedetection.io has a small plugin in it that sends the numbers of a product page over your own network to the price finder container, which replies with the price" width="880" />

It is two parts: a plugin for changedetection.io (`pip install changedetection.io-price-finder-ml`) and a small
container that the plugin asks. Setting it up takes two commands and one setting, see the
**[deep dive](https://github.com/dgtlmoon/changedetection.io-price-finder-ML/blob/master/README-deepdive.md#set-it-up)**.

## More

- **[The deep dive](https://github.com/dgtlmoon/changedetection.io-price-finder-ML/blob/master/README-deepdive.md)**: how it works, every setting, all the numbers and how they were measured.
- **[The container](https://github.com/dgtlmoon/changedetection.io-price-finder-ML/tree/master/price-finder-ml-server)**: what to send it, what it answers, the dashboard, training it again.

Licence: [Apache 2.0](https://github.com/dgtlmoon/changedetection.io-price-finder-ML/blob/master/LICENSE).

Not to be confused with the built-in ['Bring Your Own Key' support for AI/LLM](https://changedetection.io/tutorial/ai-summary-and-change-detection-bring-your-own-key)
of changedetection.io.
