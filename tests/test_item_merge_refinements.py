from searchio.fuse import merge_items, strip_trackers
from searchio.models import Item, Price


def _all_urls(items):
    urls = [i.url for i in items if i.url]
    for i in items:
        urls.extend(o["url"] for o in i.meta.get("offers", []) if o.get("url"))
    return urls


def test_same_url_across_identities_collapses_to_best_verified_offer():
    url = "https://www.walmart.com/ip/123456789"
    items = [
        Item(title="Unverified embed copy", url=url, identity="title:cheap-variant",
             price=Price(amount=198.0, currency="USD"), verified=False),
        Item(title="Sony WH-1000XM5", url=url, identity="model:1000xm5",
             price=Price(amount=328.0, currency="USD"), verified=True,
             availability="InStock"),
        Item(title="Sony WH-1000XM5 elsewhere", url="https://seller.example.com/wh1000xm5",
             identity="model:1000xm5", seller="seller.example.com",
             price=Price(amount=298.0, currency="USD"), verified=True,
             availability="InStock"),
    ]
    out = merge_items(items)

    assert len(out) == 1
    assert out[0].title == "Sony WH-1000XM5 elsewhere"
    assert out[0].verified is True
    assert out[0].price.amount == 298.0
    assert out[0].meta["offer_count"] == 2
    assert any(o["price"] == 328.0 for o in out[0].meta["offers"])
    urls = _all_urls(out)
    assert len(urls) == len(set(urls)) == 2
    assert sorted(urls) == sorted([url, "https://seller.example.com/wh1000xm5"])


def test_same_url_shared_by_groups_and_loner_never_repeats():
    shared = "https://shop.example.com/product/42?utm_source=feed&srsltid=abc"
    items = [
        Item(title="Group A listing", url=shared, identity="mpn:42a",
             price=Price(amount=40.0), verified=False),
        Item(title="Group B listing", url=shared, identity="mpn:42b",
             price=Price(amount=45.0), verified=True),
        Item(title="Loner listing", url="https://shop.example.com/product/42",
             identity="", price=Price(amount=35.0), verified=False),
        Item(title="Other group B offer", url="https://other.example.com/42",
             identity="mpn:42b", price=Price(amount=50.0), verified=True),
    ]
    out = merge_items(items)

    assert len(out) == 1
    assert out[0].title == "Group B listing"
    assert out[0].url == "https://shop.example.com/product/42"
    assert out[0].price.amount == 45.0
    urls = _all_urls(out)
    assert len(urls) == len(set(urls)) == 2


def test_urlless_items_remain_separate():
    items = [
        Item(title="No URL A", url="", identity=""),
        Item(title="No URL B", url="", identity=""),
        Item(title="No URL C", url="", identity="mpn:x"),
        Item(title="No URL D", url="", identity="mpn:x"),
    ]
    out = merge_items(items)
    assert sum(1 for i in out if not i.url) == 3


def test_sony_srsltid_and_click_trackers_stripped_but_content_params_kept():
    raw_url = ("https://www.sony.com/electronics/headphones/wh-1000xm5"
               "?srsltid=AbC123&utm_medium=cpc&gclid=xyz&p=2&id=99&variant=black&ref=specs#details")
    expected = "https://www.sony.com/electronics/headphones/wh-1000xm5?p=2&id=99&variant=black&ref=specs#details"
    assert strip_trackers(raw_url) == expected

    items = [
        Item(title="Sony", url=raw_url, identity="model:1000xm5", price=Price(amount=399.0)),
        Item(title="Sony duplicate via tracker",
             url="https://www.sony.com/electronics/headphones/wh-1000xm5?p=2&id=99&variant=black&ref=specs&fbclid=z",
             identity="slug:sony-wh1000xm5", price=Price(amount=389.0), verified=True),
    ]
    out = merge_items(items)
    assert len(out) == 1
    assert out[0].price.amount == 389.0
    assert out[0].url == expected.split("#", 1)[0]
    for u in _all_urls(out):
        assert "srsltid" not in u and "utm_" not in u and "gclid" not in u and "fbclid" not in u
        assert "p=2" in u and "id=99" in u and "variant=black" in u and "ref=specs" in u


def test_offer_urls_are_stripped_and_distinct_content_urls_preserved():
    items = [
        Item(title="Black", url="https://shop.example.com/p?variant=black&utm_source=a",
             identity="model:1", price=Price(amount=50.0), seller="s1"),
        Item(title="White", url="https://shop.example.com/p?variant=white&utm_source=b",
             identity="model:1", price=Price(amount=60.0), seller="s2"),
        Item(title="Other page param", url="https://shop.example.com/p?p=2&variant=black",
             identity="model:1", price=Price(amount=55.0), seller="s3"),
    ]
    out = merge_items(items)
    assert len(out) == 1
    urls = _all_urls(out)
    assert len(urls) == len(set(urls)) == 3
    assert set(urls) == {
        "https://shop.example.com/p?variant=black",
        "https://shop.example.com/p?variant=white",
        "https://shop.example.com/p?p=2&variant=black",
    }
    assert all("utm_source" not in o["url"] for o in out[0].meta["offers"])


def test_currency_and_availability_semantics_unchanged_with_global_url_dedupe():
    shared = "https://shop.example.com/us-item?utm_campaign=x"
    items = [
        Item(title="EUR duplicate", url=shared, identity="other-id",
             price=Price(amount=1.0, currency="EUR"), verified=False),
        Item(title="USD live A", url=shared, identity="model:usd",
             price=Price(amount=250.0, currency="USD"), verified=True, availability="InStock"),
        Item(title="USD stale cheaper", url="https://b.example.com/1", identity="model:usd",
             price=Price(amount=100.0, currency="USD"), availability="OutOfStock"),
        Item(title="USD live B", url="https://c.example.com/1", identity="model:usd",
             price=Price(amount=240.0, currency="USD"), availability="InStock"),
        Item(title="EUR minority", url="https://eu.example.com/1", identity="model:usd",
             price=Price(amount=5.0, currency="EUR")),
        Item(title="Second USD group", url="https://d.example.com/1", identity="model:other",
             price=Price(amount=300.0, currency="USD")),
    ]
    out = merge_items(items)

    assert len(out) == 2
    usd = next(i for i in out if i.identity == "model:usd")
    assert usd.price.amount == 240.0
    assert usd.availability == "InStock"
    assert usd.url == "https://c.example.com/1"
    offer_currencies = sorted(o["currency"] for o in usd.meta["offers"])
    assert offer_currencies == ["EUR", "USD", "USD"]
    assert out[0] is usd
    assert all("utm_" not in u for u in _all_urls(out))
    urls = _all_urls(out)
    assert len(urls) == len(set(urls))
