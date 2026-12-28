import json

from searchio.extract import (
    _rec_row,
    embedded_items_from_html,
    price_from_detail_html,
    price_from_meta,
)


class TestVisibleDomPrice:
    def test_amazon_like_price_dom_with_carousel_decoy(self):
        url = "https://www.amazon.com/dp/B09XS7JWHH"
        html = f"""<!doctype html><html><head><title>Sony WH-1000XM5 Wireless Headphones - Black</title></head>
        <body>
          <div id="dp">
            <h1 id="productTitle">Sony WH-1000XM5 Wireless Noise Canceling Headphones</h1>
            <div class="a-price aok-align-center" data-a-size="xl">
              <span class="a-offscreen">$348.00</span>
              <span class="a-price-whole">348</span><span class="a-price-fraction">00</span>
            </div>
          </div>
          <div class="carousel related-products">
            <div class="a-price"><span class="a-offscreen">$19.99</span>
              <span class="a-price-whole">19</span><span class="a-price-fraction">99</span></div>
          </div>
        </body></html>"""
        p = price_from_detail_html(html, url)
        assert p.amount == 348.0 and p.currency == "USD"
        # No Product JSON-LD and no meta price: the legacy readers miss this page.
        assert price_from_meta(html).amount is None
        assert items_from_html_missing(html, url) == []

    def test_amazon_whole_and_fraction_without_offscreen(self):
        url = "https://www.amazon.com/dp/B000000001"
        html = """<html><head><title>Logitech MX Master 3S Wireless Mouse</title></head><body>
        <main><div class="a-price"><span class="a-price-symbol">$</span>
        <span class="a-price-whole">99</span><span class="a-price-fraction">95</span></div></main>
        </body></html>"""
        p = price_from_detail_html(html, url)
        assert p.amount == 99.95 and p.currency == "USD"

    def test_itemprop_data_price_and_semantic_class(self):
        url = "https://shop.example.com/product/abc-123456"
        micro = f"""<html><head><title>Acme X200 Blender</title></head>
        <body><div itemscope><span itemprop="price" content="129.90">129,90 €</span></div></body></html>"""
        p = price_from_detail_html(micro, url)
        assert p.amount == 129.90

        datap = """<html><head><title>Acme X200 Blender</title></head>
        <body><div data-price="79.50" data-currency="EUR">79,50</div></body></html>"""
        p = price_from_detail_html(datap, url)
        assert p.amount == 79.5 and p.currency == "EUR"

        sem = """<html><head><title>Acme X200 Blender</title></head>
        <body><div class="product-details"><span class="product-price">89,95 €</span></div></body></html>"""
        p = price_from_detail_html(sem, url)
        assert p.amount == 89.95 and p.currency == "EUR"

    def test_default_currency_used_for_bare_number(self):
        url = "https://shop.example.de/produkt/sony-987654"
        html = """<html><head><title>Sony WH-1000XM5</title></head>
        <body><span class="price-value">349,00</span></body></html>"""
        p = price_from_detail_html(html, url, default_currency="EUR")
        assert p.amount == 349.0 and p.currency == "EUR"

    def test_unrelated_prices_and_non_detail_url_rejected(self):
        # Search/category URL is never a detail page, even with price markup.
        list_url = "https://www.amazon.com/s?k=sony+headphones"
        html = """<html><head><title>Sony WH-1000XM5</title></head>
        <body><main><span class="a-price"><span class="a-offscreen">$19.99</span></span></main></body></html>"""
        assert price_from_detail_html(html, list_url).amount is None

        # A price buried in a carousel or header only is never the page's price.
        url = "https://shop.example.com/product/123456"
        carousel_only = """<html><head><title>Sony WH-1000XM5</title></head><body>
        <div id="related-items-carousel"><span itemprop="price" content="23.00">$23</span></div>
        <aside><span class="price">$18.00</span></aside>
        </body></html>"""
        assert price_from_detail_html(carousel_only, url).amount is None

    def test_itemprop_currency_from_sibling(self):
        url = "https://shop.example.com/p/554433"
        html = """<html><head><title>Acme X200 Blender</title></head><body>
        <div itemscope itemtype="https://schema.org/Product">
          <meta itemprop="priceCurrency" content="GBP">
          <span itemprop="price" content="199.00">199</span>
        </div></body></html>"""
        p = price_from_detail_html(html, url, default_currency="USD")
        assert p.amount == 199.0 and p.currency == "GBP"


def items_from_html_missing(html: str, url: str) -> list:
    from searchio.extract import items_from_html

    return items_from_html(html, url)


class TestEmbeddedStateOffers:
    def test_next_data_walmart_like_nested_price(self):
        url = "https://www.walmart.com/ip/123456789"
        state = {
            "props": {
                "pageProps": {
                    "initialData": {
                        "data": {
                            "product": {
                                "title": "Sony WH-1000XM5 Wireless Noise Canceling Headphones",
                                "id": "123456789",
                                "canonicalUrl": "/ip/123456789",
                                "brand": "Sony",
                                "priceInfo": {
                                    "currentPrice": {
                                        "price": 328.0,
                                        "currencyCode": "USD",
                                        "priceString": "$328",
                                    },
                                    "wasPrice": {"price": 399.99},
                                },
                            },
                            "recommendations": [
                                {"title": "Generic Travel Case", "priceInfo": {"currentPrice": {"price": 12.5}}}
                            ],
                        }
                    }
                }
            }
        }
        html = (
            "<html><head><title>Sony WH-1000XM5 Wireless Noise Canceling Headphones - Walmart.com</title></head>"
            "<body><script id='__NEXT_DATA__' type='application/json'>"
            + json.dumps(state)
            + "</script></body></html>"
        )
        items = embedded_items_from_html(html, url)
        assert items
        top = items[0]
        assert top.price.amount == 328.0 and top.price.currency == "USD"
        assert top.price.amount != 399.99
        assert top.title.startswith("Sony WH-1000XM5")
        assert top.identity
        assert top.verified is False  # marketplace layer stamps verification
        assert top.url == url or top.url.endswith("/ip/123456789")
        assert all(i.price.amount != 12.5 for i in items)

        p = price_from_detail_html(html, url)
        assert p.amount == 328.0 and p.currency == "USD"

    def test_next_data_price_string_european_format(self):
        url = "https://www.target.com/p/sony-wh-1000xm5/-/A-87654321"
        state = {
            "props": {
                "pageProps": {
                    "product": {
                        "productName": "Sony WH-1000XM5",
                        "price": {"formatted_current_price": "1.299,00 €", "currencyCode": "EUR"},
                    }
                }
            }
        }
        # Non-ASCII currency in a formatted string key shape.
        html = (
            "<html><head><title>Sony WH-1000XM5 | Target</title></head><body>"
            '<script id="__NEXT_DATA__">'
            + json.dumps(state, ensure_ascii=False)
            + "</script></body></html>"
        )
        items = embedded_items_from_html(html, url, default_currency="EUR")
        assert items and items[0].price.amount == 1299.0 and items[0].price.currency == "EUR"

    def test_preloaded_state_offer_european(self):
        url = "https://www.mediamarkt.de/de/product/_sony-wh-1000xm5-1234567.html"
        payload = {
            "productDetails": {
                "product": {
                    "name": "Sony WH-1000XM5 Bluetooth Kopfhörer",
                    "sku": "1234567",
                    "offers": {
                        "@type": "Offer",
                        "price": "1.299,00",
                        "priceCurrency": "EUR",
                        "availability": "https://schema.org/InStock",
                    },
                }
            }
        }
        html = (
            "<html><head><title>Sony WH-1000XM5 Bluetooth Kopfhörer - MediaMarkt</title></head><body>"
            "<script>window.__PRELOADED_STATE__ = "
            + json.dumps(payload, ensure_ascii=False)
            + ";</script></body></html>"
        )
        items = embedded_items_from_html(html, url, default_currency="EUR")
        assert items
        assert items[0].price.amount == 1299.0 and items[0].price.currency == "EUR"
        assert items[0].availability == "InStock"

        # Also an AggregateOffer nested price + explicit default currency when priceCurrency absent.
        payload2 = {"p": {"title": "Sony WH-1000XM5", "offers": {"@type": "AggregateOffer", "lowPrice": "129,90"}}}
        html2 = (
            "<html><head><title>Sony WH-1000XM5</title></head><body>"
            "<script>window.__PRELOADED_STATE__ = "
            + json.dumps(payload2)
            + ";</script></body></html>"
        )
        items2 = embedded_items_from_html(html2, url, default_currency="EUR")
        assert items2 and items2[0].price.amount == 129.90 and items2[0].price.currency == "EUR"

    def test_unrelated_embedded_carousel_rejected(self):
        url = "https://www.amazon.com/dp/B09XS7JWHH"
        state = {
            "product": {"title": "Sony WH-1000XM5 Wireless Headphones"},
            "related": [
                {"@type": "Product", "name": "Generic Carrying Case", "offers": {"price": 23.0}},
                {"@type": "Product", "name": "Sony WH-1000XM5 Carrying Case Pouch", "offers": {"price": 29.0}},
                {"@type": "Offer", "price": 41.0, "priceCurrency": "USD"},
            ],
        }
        # The bare Offer under "related" is a direct dict; make sure an unrelated
        # product's nested offers never leak, and non-matching titles never emit.
        html = (
            "<html><head><title>Sony WH-1000XM5 Wireless Headphones</title></head><body>"
            '<script id="__NEXT_DATA__">' + json.dumps(state) + "</script></body></html>"
        )
        items = embedded_items_from_html(html, url)
        assert all(i.price.amount not in (23.0, 29.0, 41.0) for i in items)

        # Only a carousel present: no item, no price.
        only_carousel = {
            "carousel": [
                {"@type": "Product", "name": "Generic Carrying Case", "offers": {"price": 23.0}},
                {"title": "Other Brand Headphones", "price": 99.0},
            ]
        }
        html2 = (
            "<html><head><title>Sony WH-1000XM5</title></head><body>"
            '<script id="__NEXT_DATA__">' + json.dumps(only_carousel) + "</script></body></html>"
        )
        assert embedded_items_from_html(html2, url) == []
        assert price_from_detail_html(html2, url).amount is None

    def test_non_product_json_script_island(self):
        url = "https://shop.example.com/products/widget-x100"
        html = """<html><head><title>Acme X100 Widget</title></head><body>
        <script type="application/json" id="product-json">
        {"product": {"title": "Acme X100 Widget", "priceString": "$54.25"}}
        </script></body></html>"""
        items = embedded_items_from_html(html, url)
        assert items and items[0].price.amount == 54.25 and items[0].price.currency == "USD"
        assert price_from_detail_html(html, url).amount == 54.25


class TestRecRowEuropeanDecimals:
    def test_german_thousands_decimal_eur(self):
        rec = {
            "name": "Sony WH-1000XM5",
            "price": "1.299,00",
            "priceCurrency": "EUR",
            "url": "https://shop.example.de/p/123456",
        }
        row, key, named, _ = _rec_row(rec, "https://shop.example.de/p/123456")
        assert "1,299 EUR" in row
        assert "129,900" not in row and "1.299 EUR" not in row

    def test_decimal_comma_and_symbol_forms(self):
        rec = {
            "name": "Sennheiser Momentum 4",
            "price": "1.299,50",
            "priceCurrency": "EUR",
            "url": "https://shop.example.de/p/123457",
        }
        row, *_ = _rec_row(rec, "https://shop.example.de/p/123457")
        assert "1,299.50 EUR" in row

        rec_sym = {
            "name": "Bose QuietComfort Ultra",
            "price": "€1.299,00",
            "url": "https://shop.example.de/p/123458",
        }
        row2, *_ = _rec_row(rec_sym, "https://shop.example.de/p/123458")
        assert "1,299 EUR" in row2

        rec_us = {
            "name": "Sony WH-1000XM5",
            "price": "1,299.00",
            "url": "https://shop.example.com/p/123459",
        }
        row3, *_ = _rec_row(rec_us, "https://shop.example.com/p/123459")
        assert "$1,299" in row3


class TestBounds:
    def test_deep_nesting_and_large_html_do_not_crash(self):
        url = "https://shop.example.com/product/123456"
        deep: dict = {}
        cur = deep
        for _ in range(500):
            nxt: dict = {}
            cur["child"] = nxt
            cur = nxt
        cur["title"] = "Acme X200 Blender"
        cur["price"] = 99.0
        html = (
            "<html><head><title>Acme X200 Blender</title></head><body>"
            '<script id="__NEXT_DATA__">' + json.dumps(deep) + "</script>"
            + " " * (9 * 1024 * 1024)
            + "</body></html>"
        )
        items = embedded_items_from_html(html, url)
        assert isinstance(items, list)
        p = price_from_detail_html(html, url)
        assert p.amount is None or isinstance(p.amount, float)

    def test_empty_and_missing_title_safe(self):
        assert embedded_items_from_html("", "https://shop.example.com/product/1") == []
        p = price_from_detail_html("<html></html>", "https://shop.example.com/product/1")
        assert p.amount is None
