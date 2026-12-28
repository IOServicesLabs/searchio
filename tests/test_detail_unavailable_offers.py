import json

from searchio.extract import (
    embedded_items_from_html,
    items_from_html,
    price_from_detail_html,
    price_from_meta,
)


def _graphql_page(product: dict, page_title: str) -> str:
    payload = {
        "props": {
            "pageProps": {
                "preloadedQuery": {
                    "rawResponse": {"data": {"product": product}},
                }
            }
        }
    }
    return (
        f'<html><head><title>{page_title}</title></head><body>'
        f'<script id="__NEXT_DATA__" type="application/json">{json.dumps(payload)}</script>'
        "</body></html>"
    )


class TestDetailOfferAvailability:
    def test_in_stock_vat_money_amount_inclusive_extracted_without_jsonld(self):
        url = "https://www.digitec.ch/en/s1/product/dell-pro-15-essential-67145168"
        html = _graphql_page(
            {
                "@type": "Product",
                "name": "Pro 15 Essential PV15250",
                "price": {
                    "amountInclusive": 882.28,
                    "currency": "CHF",
                    "amountExclusive": 816.17,
                    "__typename": "VatMoney",
                },
                "offer": {"shopOfferId": "abc", "__typename": "ProductOffer"},
                "canAddToCart": True,
            },
            "Dell Pro 15 Essential PV15250 - buy at Digitec",
        )
        p = price_from_detail_html(html, url, default_currency="CHF")
        assert (p.amount, p.currency) == (882.28, "CHF")
        items = embedded_items_from_html(html, url, default_currency="CHF")
        assert [(i.price.amount, i.price.currency) for i in items] == [(882.28, "CHF")]

    def test_out_of_stock_fallback_price_and_related_cards_never_become_offers(self):
        url = "https://www.digitec.ch/en/s1/product/dell-laptop-15-61849750"
        page = _graphql_page(
            {
                "name": "Laptop 15 DC15250 W11P i5",
                "offer": None,
                "price": None,
                "canAddToCart": False,
                "availability": None,
                "insteadOfPrice": None,
                "offers": {"banner": None, "relevantOffers": {"totalCount": 0, "edges": []}},
                "fallbackPrice": {"amountInclusive": 689, "currency": "CHF"},
            },
            "Dell Laptop 15 DC15250 W11P i5 - buy at Digitec",
        )
        related = (
            '<div class="related-products"><span class="product-price">CHF 568.21</span></div>'
            '<div>Currently out of stock</div>'
        )
        html = page.replace("</body>", related + "</body>")

        assert price_from_meta(html, default_currency="CHF").amount is None
        assert embedded_items_from_html(html, url, default_currency="CHF") == []
        assert price_from_detail_html(html, url, default_currency="CHF").amount is None
        assert all(i.price.amount is None for i in items_from_html(html, url, default_currency="CHF"))

    def test_discontinued_product_with_fallback_price_has_no_offer(self):
        url = "https://www.digitec.ch/de/s1/product/asus-vivobook-46368532"
        html = _graphql_page(
            {
                "name": "VIVOBOOK 15X X1504VA",
                "offer": None,
                "price": None,
                "canAddToCart": False,
                "fallbackPrice": {"amountInclusive": 649, "currency": "CHF"},
            },
            "ASUS VIVOBOOK 15X X1504VA - Digitec",
        ) + '<div class="related-products"><span itemprop="price" content="905.28">905.28</span></div>'
        assert price_from_detail_html(html, url, default_currency="CHF").amount is None
        assert embedded_items_from_html(html, url, default_currency="CHF") == []
