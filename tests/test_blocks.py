"""Block classification: the decision that drives every tier escalation.

These cases are the ones that were actually wrong at some point during
development, which is why they are the ones worth keeping.
"""

from __future__ import annotations

import pytest

from searchio.net.blocks import classify, identify_vendor, visible_text

HTML = "text/html"


def page(body: str) -> str:
    return f"<html><body>{body}</body></html>"


def prose(n: int = 40) -> str:
    return "Real article content that a reader would actually want to read. " * n


class TestVendor:
    def test_cloudflare_from_header(self):
        assert identify_vendor({"cf-mitigated": "challenge"}) == "cloudflare"

    def test_cloudflare_from_server(self):
        assert identify_vendor({"server": "cloudflare"}) == "cloudflare"

    def test_datadome_from_cookie(self):
        assert identify_vendor({"set-cookie": "datadome=xyz; Path=/"}) == "datadome"

    def test_akamai_from_cookie(self):
        assert identify_vendor({"set-cookie": "_abck=abc"}) == "akamai"

    def test_perimeterx_from_cookie(self):
        assert identify_vendor({"set-cookie": "_pxvid=1"}) == "perimeterx"

    def test_none_for_plain(self):
        assert identify_vendor({"content-type": HTML}) is None


class TestBlocked:
    def test_403_is_blocked(self):
        v = classify(403, {"server": "cloudflare"}, page("nope"))
        assert v.blocked and v.vendor == "cloudflare"

    def test_403_perimeterx_names_itself_in_the_body(self):
        # Live zillow.com wall (2026-09-16): the 403 body is exactly the
        # 20-byte string "perimeterx_challenge" with no PX header or cookie
        # tell. Without a body fallback the verdict is vendor None -- an
        # anonymous wall the rescue policy can't act on, when a PX challenge
        # is exactly what the challenge browser clears.
        v = classify(403, {"content-type": HTML}, "perimeterx_challenge")
        assert v.blocked and v.vendor == "perimeterx"

    def test_403_large_body_mentioning_perimeterx_is_not_stamped(self):
        # The size gate is load-bearing: a big page that merely mentions the
        # string (docs, incident postmortem) is not a PX wall.
        v = classify(403, {"content-type": HTML}, prose(120) + " perimeterx_challenge " + prose(120))
        assert v.blocked and v.vendor is None

    def test_429_is_an_honest_refusal_not_a_wall(self):
        # A rate limit is a throttle instruction (Retry-After), not a
        # challenge: blocked=True made 429 rescue-worthy, i.e. a rate limit
        # could boot the challenge browser -- waste plus abuse. Demoted in
        # iteration 19 (span ctl.http_429_honest* pins no challenge boot).
        v = classify(429, {}, page("slow down"))
        assert not v.blocked and not v.ok and v.reason == "http_429"

    def test_cloudflare_interstitial(self):
        v = classify(200, {"content-type": HTML}, page("Just a moment..."))
        assert v.blocked

    def test_challenge_widget_on_empty_page(self):
        v = classify(200, {"content-type": HTML}, page('<div class="anomaly-modal">x</div>'))
        assert v.blocked

    def test_waf_503_is_a_challenge(self):
        v = classify(503, {"cf-mitigated": "challenge"}, page("x"))
        assert v.blocked

    def test_origin_503_is_not_a_block(self):
        # No WAF fingerprint: this is the site being down, and escalating to a
        # browser would waste a launch on an outage.
        v = classify(503, {}, page("maintenance"))
        assert not v.blocked and not v.ok


class TestNotBlocked:
    def test_real_page_is_ok(self):
        assert classify(200, {"content-type": HTML}, page(prose())).ok

    def test_article_mentioning_captcha_is_not_a_block(self):
        # The regression that matters: a support article about CAPTCHAs is a
        # perfectly good page.
        v = classify(200, {"content-type": HTML}, page("<h1>Fixing a captcha loop</h1>" + prose()))
        assert v.ok, v.reason

    def test_large_page_referencing_turnstile_is_not_a_block(self):
        # A 100 KB SERP that merely references Cloudflare Turnstile in some
        # unrelated script is not a challenge page.
        body = page(prose(200) + '<script src="cf-turnstile.js"></script>')
        assert classify(200, {"content-type": HTML}, body).ok

    def test_json_is_always_usable(self):
        v = classify(200, {"content-type": "application/json"}, '{"a":1}')
        assert v.ok and v.reason == "structured"

    def test_empty_structured_body_is_not_a_page(self):
        # Bug 48 (iteration 35, DeepSeek blocks.py review): the structured
        # (json/xml/csv) win returned ok with text_len=len(body) BEFORE any
        # content check, so an EMPTY body under a json content-type scored ok
        # -- the silent false-ok this module exists to prevent (a truncated
        # or stub API response served as a retrieval). A valid-but-empty
        # result ("[]"/"{}") is real data and stays ok.
        for empty in ("", "   ", "\n\t"):
            v = classify(200, {"content-type": "application/json"}, empty)
            assert not v.ok, repr(empty)
        assert classify(200, {"content-type": "application/json"}, "[]").ok
        assert classify(200, {"content-type": "application/xml"}, "<r/>").ok


class TestUnusable:
    def test_empty_react_mount(self):
        v = classify(200, {"content-type": HTML}, page('<div id="root"></div>'))
        assert not v.ok and not v.blocked and v.reason == "empty_mount"

    def test_js_required_notice(self):
        v = classify(200, {"content-type": HTML}, page("You need to enable JavaScript to run"))
        assert not v.ok and v.reason == "js_required"

    def test_thin_page(self):
        v = classify(200, {"content-type": HTML}, page("hi"))
        assert not v.ok and v.reason.startswith("too_thin")

    def test_pdf_is_not_html(self):
        v = classify(200, {"content-type": "application/pdf"}, "%PDF-1.4")
        assert not v.ok and v.reason.startswith("not_html")

    def test_binary_magic_outranks_a_text_label(self):
        # Bug 20: tier-2 sidecar envelopes fabricated content-type text/html
        # for every body, and a PDF's ASCII operator stream cleared the body
        # heuristics -- control bytes shipped as an ok page (bench/span.py
        # bulk seed 113, two live PDFs). The magic at byte zero settles it.
        pdf = "%PDF-1.7\n" + "\x00\x01\x02obj stream BT /F1 Tf ET\n" * 400
        for label in ("text/html", "text/plain", ""):
            v = classify(200, {"content-type": label} if label else {}, pdf)
            assert not v.ok and v.reason == "binary:application/pdf", label

    def test_binary_magic_covers_the_common_downloads(self):
        cases = [
            ("PK\x03\x04" + "\x00" * 50, "binary:application/zip"),
            ("\x89PNG\r\n\x1a\n" + "\x00" * 50, "binary:image/png"),
            ("\xff\xd8\xff\xe0" + "\x00" * 50, "binary:image/jpeg"),
            ("GIF89a" + "\x00" * 50, "binary:image/gif"),
            ("\x1f\x8b\x08" + "\x00" * 50, "binary:application/gzip"),
            ("7z\xbc\xaf\x27\x1c" + "\x00" * 50, "binary:application/x-7z-compressed"),
        ]
        for body, reason in cases:
            v = classify(200, {"content-type": "text/html"}, body)
            assert not v.ok and v.reason == reason, body[:8]

    def test_magic_does_not_overrule_an_honest_binary_label(self):
        # The structured/not_html branches already handle these; the sniff
        # only arbitrates text-ish lies. A JSON content-type with a JSON body
        # must keep winning even when the payload quotes a magic string.
        v = classify(200, {"content-type": "application/json"}, '{"a":1}')
        assert v.ok

    def test_mojibake_is_unusable_not_a_page(self):
        # Bug 23: a Shift_JIS page lossy-UTF-8'd arrives heavy with U+FFFD.
        # Scoring the stew as a clean ok hands the agent decode garbage --
        # the same silent-wrong-answer class as the empty shell. text_len=0
        # pins that the ladder's thin-page fallback cannot resurrect it.
        stew = "english words " * 40 + "\ufffd" * 40
        v = classify(200, {"content-type": HTML}, page(stew))
        assert not v.ok and not v.blocked
        assert v.reason.startswith("mojibake:")
        assert v.text_len == 0

    def test_stray_replacement_chars_do_not_condemn_a_page(self):
        # A couple of U+FFFD in otherwise real prose is the page's own
        # problem, not a decode failure -- density is the signal.
        body = prose(40) + " \ufffd \ufffd "
        v = classify(200, {"content-type": HTML}, page(body))
        assert v.ok

    def test_bot_wall_outranks_mojibake(self):
        # Wall markers are ASCII and survive a wrong decode; "blocked" drives
        # the more useful behavior (rescue/climb), so it wins over mojibake.
        body = "Just a moment... " + "\ufffd" * 40
        v = classify(200, {"content-type": HTML}, page(body))
        assert not v.ok and v.blocked


def test_visible_text_strips_scripts_and_styles():
    html = "<style>a{color:red}</style><script>var x=1</script><p>Hello world</p>"
    assert visible_text(html).strip() == "Hello world"


def test_control_characters_are_not_visible_text():
    # A corrupt/binary payload answered as text/html must measure as no text,
    # not as a page full of "characters". bench/span.py ctl.garbage_body.
    garbage = "\x07\x0b\x0e\x1f" * 300
    assert visible_text(garbage) == ""
    v = classify(200, {"content-type": HTML}, garbage)
    assert not v.ok, "control-char garbage classified as a usable page"
    # ...while ordinary formatting whitespace survives untouched.
    assert visible_text("a\tb\nc\rd") == "a b c d"


class TestSolvedChallengeIsNotABlock:
    """A solved Turnstile leaves its widget in the DOM.

    nowsecure.nl serves its success page -- the word "NOWSECURE" -- with the
    cf-turnstile element still attached. Reading that markup as a wall discards
    a page the browser had already earned.
    """

    def test_turnstile_markup_alone_is_not_a_block(self):
        body = page(
            '<div class="cf-turnstile" data-sitekey="x"></div>'
            "<h1>NOWSECURE</h1><p>by nodriver</p>"
        )
        v = classify(200, {"content-type": HTML}, body, min_text=20)
        assert not v.blocked, v.reason

    def test_real_cloudflare_interstitial_still_blocks(self):
        body = page('<div class="cf-turnstile"></div><h1>Just a moment...</h1>')
        assert classify(200, {"content-type": HTML}, body).blocked

    def test_perimeterx_widget_on_an_empty_page_still_blocks(self):
        assert classify(200, {"content-type": HTML}, page('<div id="px-captcha"></div>')).blocked


class TestVisibleTextBounded:
    """visible_text must stay linear on hostile markup (bug 47, iteration 35).

    The script/style stripper used ``<(script|style|noscript)\b[^>]*>.*?</\1>``
    (DOTALL): a body with many UNCLOSED <script> opens made each open's ``.*?``
    scan to EOF -- O(K*N) quadratic, minutes on a ~3 MB body that fits inside
    the fetch cap. classify() runs visible_text on every fetched body, so
    one hostile page wedges the whole ladder. The unrolled pattern is linear.
    """

    def test_unclosed_script_opens_do_not_hang(self):
        import time

        body = "<script>" * 300000  # ~2.4 MB of unclosed opens
        t = time.perf_counter()
        out = visible_text(body)
        dt = time.perf_counter() - t
        assert dt < 5.0, f"visible_text took {dt:.1f}s -- quadratic regression"
        assert out == "", "unclosed script content must still be stripped"

    def test_scripts_and_styles_still_stripped(self):
        assert visible_text("<p>keep</p><script>evil()</script><p>this</p>") == "keep this"
        assert visible_text("a<script>x</script>b<style>y</style>c") == "a b c"
        # adjacent blocks stop at the first close, not the last
        assert visible_text("<script>a</script>MID<script>b</script>END") == "MID END"


class TestEdgeReferencePages:
    """A CDN edge's refusal ID on a nearly empty 200 page is a vendor block
    (live: a listings site served "page unavailable ... Incident Number:
    18.2a34d517.1793229018.7253767" at tier 0, read as content)."""

    UNAVAILABLE = ("<html><head><title>Example - page unavailable</title></head><body>"
                   "<p>We're sorry for any inconvenience, but the site is currently unavailable.</p>"
                   "<p>Incident Number: 18.2a34d517.1793229018.7253767</p></body></html>")
    DENIED = ("<html><head><title>Oops</title></head><body><h1>Not allowed</h1>"
              "<p>Reference #18.1334d517.1793229027.69e9307</p></body></html>")

    def test_incident_number_page_is_blocked(self):
        v = classify(200, {"content-type": "text/html"}, self.UNAVAILABLE)
        assert v.blocked and v.reason == "edge_ref" and v.vendor == "akamai"

    def test_reference_hash_page_is_blocked(self):
        v = classify(200, {"content-type": "text/html"}, self.DENIED)
        assert v.blocked and v.reason == "edge_ref"

    def test_a_real_page_quoting_a_reference_is_not(self):
        body = ("<html><body><article>" + ("Real article text about CDN errors. " * 60)
                + "Reference #18.2a34d517.1793229018.7253767</article></body></html>")
        assert not classify(200, {"content-type": "text/html"}, body).blocked

    def test_an_ordinary_reference_number_is_not(self):
        body = "<html><body><p>Order confirmed. Reference #12345. Thanks!</p></body></html>"
        assert classify(200, {"content-type": "text/html"}, body).reason != "edge_ref"


class TestVendorWallsFoundLive:
    """Two walls the classifier misread on 2026-12-04, so no other identity
    was ever tried: zillow.com (PerimeterX) and reuters.com (DataDome)."""

    PX_PAGE = ('<!DOCTYPE html><html><head><meta name="description" content="px-captcha">'
               "<title>Access to this page has been denied</title></head><body><script>"
               "window._pxAppId = 'PXHYx10rg3'; var pxCaptchaSrc = '/HYx10rg3/captcha/captcha.js';"
               "</script>" + "<!-- pad -->" * 400 + "</body></html>")
    DD_PAGE = ('<html lang="en"><head><title>reuters.com</title></head><body style="margin:0">'
               '<p id="cmsg">Please enable JS and disable any ad blocker</p>'
               "<script>var dd={'rt':'i','cid':'AHrl','host':'geo.captcha-delivery.com'}</script>"
               '<script src="https://ct.captcha-delivery.com/i.js"></script></body></html>')

    def test_a_perimeterx_403_is_named_by_its_header(self):
        v = classify(403, {"x-px-blocked": "1", "content-type": "text/html"}, "<html>denied</html>")
        assert (v.blocked, v.vendor, v.reason) == (True, "perimeterx", "http_403")

    def test_a_perimeterx_captcha_page_is_named_by_its_markup(self):
        assert 4000 < len(self.PX_PAGE) < 16000
        v = classify(403, {"content-type": "text/html"}, self.PX_PAGE)
        assert (v.blocked, v.vendor) == (True, "perimeterx")

    def test_a_datadome_401_is_a_wall_not_a_login(self):
        v = classify(401, {"x-datadome": "protected", "x-dd-b": "3",
                           "set-cookie": "datadome=abc", "content-type": "text/html"}, self.DD_PAGE)
        assert (v.ok, v.blocked, v.vendor, v.reason) == (False, True, "datadome", "http_401_challenge")

    def test_the_401_wall_is_named_from_the_body_alone(self):
        v = classify(401, {"content-type": "text/html"}, self.DD_PAGE)
        assert (v.blocked, v.vendor) == (True, "datadome")

    @pytest.mark.parametrize("headers,body", [
        ({"www-authenticate": "Basic realm=x"}, "<html><h1>Unauthorized</h1></html>"),
        # A protected site's own login answer: the vendor is there, no wall is.
        ({"x-datadome": "protected", "content-type": "application/json"}, '{"error":"login required"}'),
        ({"set-cookie": "__cf_bm=1"}, "<html><title>Sign in</title><form>password</form></html>"),
    ])
    def test_a_real_401_is_still_a_login(self, headers, body):
        v = classify(401, headers, body)
        assert (v.blocked, v.reason) == (False, "auth_required_401")

    def test_a_big_page_that_mentions_the_vendor_is_not_named(self):
        v = classify(403, {"content-type": "text/html"}, "<html>" + "px-captcha docs " * 2000 + "</html>")
        assert v.vendor is None


# ── walls found by the 90-site cheap-tier sweep (2026-12-04) ─────────────────
# Each body is a small copy of the shape the site answered with.

AKAMAI_403 = (
    "<HTML><HEAD>\n<TITLE>Access Denied</TITLE>\n</HEAD><BODY>\n<H1>Access Denied</H1>\n"
    'You don\'t have permission to access "http&#58;&#47;&#47;www&#46;shop&#46;example&#47;" on this server.<P>\n'
    "Reference&#32;&#35;18&#46;ea3dd717&#46;1796438161&#46;4b4e3045\n"
    "<P>https&#58;&#47;&#47;errors&#46;edgesuite&#46;net&#47;18&#46;ea3dd717&#46;1796438161&#46;4b4e3045</P>\n"
    "</BODY>\n</HTML>\n")

AKAMAI_BEHAVIORAL = (
    '<!DOCTYPE html><html><body><script type="text/javascript" src="/6-VK20X1/bzb9rD/Zy81Ag?v=1&amp;t=113206406">'
    '</script><div id="sec-if-cpt-container" role="main" style="display: none"><div class="behavioral-content">'
    '<div id="sec-bc-text-container"></div><div class="scf-akamai-logo-sec-abc">'
    '<p class="scf-akamai-protected-by">Powered and protected by</p>'
    '<img src="https://www.akamai.com/site/ko/images/logo/akamai-logo1.svg" alt="Akamai">'
    '<div class="akamai-privacy"><a href="https://www.akamai.com/privacy">Privacy</a></div></div></div></div>'
    "<script>(function(){var chlgeId='';})();</script></body></html>" + " " * 600)

AKAMAI_CRYPTO = (
    '<!DOCTYPE html><html lang="en"><head><title>Challenge Validation</title>'
    '<script type="text/javascript">function cp_clge_done(){location.reload(true);}</script></head><body>'
    '<div class="sec-container"><div id="sec-if-container"><iframe title="Challenge Content" id="sec-cpt-if" '
    'provider="crypto" class="crypto" challenge="eyJ0b2tlbiI6IkFBUUFBQUFP" data-duration=5 src="/tBCg/IDQp">'
    "</iframe></div></div></body></html>")

AWS_WAF_CHALLENGE = (
    '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title></title>'
    '<script type="text/javascript">window.awsWafCookieDomainList = [];'
    'window.gokuProps = {"key":"AQIDAHjcYu","iv":"grApZgE4","context":"YyDMwPPSKhw"};</script>'
    '<script src="https://7ef1a1ef43ff.us-east-1.token.awswaf.com/7ef1/challenge.js"></script></head>'
    '<body><div id="challenge-container"></div><noscript><h1>JavaScript is disabled</h1>'
    "In order to continue, we need to verify that you're not a robot.</noscript></body></html>")

KASADA_429 = (
    "<!DOCTYPE html><html><head></head><body><script>window.KPSDK={};KPSDK.now=Date.now.bind(Date);"
    'KPSDK.start=KPSDK.now();</script><script src="/149e9513-01fa-4fb0-aad4-566afd725d1b/2d206a39/'
    'ips.js?KP_UIDz=0z22P8GcEQ&amp;x-kpsdk-im=AAIEEwmhy"></script></body></html>')

PX_429 = (
    '<!DOCTYPE html><html lang="en"><head><title>Access to this page has been denied</title>'
    "<script>window._pxAppId = 'PX3Vk96I6i';window._pxJsClientSrc = '/3Vk96I6i/init.js';</script></head>"
    '<body><div class="px-captcha-container"><div id="px-captcha"></div></div></body></html>')

BOT_OR_NOT_429 = (
    "<!DOCTYPE html><html><head><title>Bot or Not?</title><script>"
    + "var cfg={\"recaptchaSiteKey\":\"6Lc\",\"app\":\"captcha-pwa\"};" * 40
    + "</script></head><body><h1>Show us your human side...</h1>"
    "<p>We can&#x27;t tell if you&#x27;re a human or a bot.</p><div id=\"captcha-box\"></div></body></html>")

AMAZON_503 = (
    "<!--\n        To discuss automated access to Amazon data please contact api-services-support@amazon.com.\n-->\n"
    "<!doctype html><html><head><title>Sorry! Something went wrong!</title></head><body>"
    '<a href="/ref=cs_503_logo"><img src="https://images-na.ssl-images-amazon.com/images/G/01/error/logo._TTD_.png" '
    'alt="Amazon.com"></a></body></html>')

F5_INTERSTITIAL = (
    "<html><head><style>html, body {margin: 0;}</style></head><body><script>window['istlWasHere'] = true; "
    "(function(z,X,N,y){var lr={},lA={};" + "lr[z]=X;" * 400 + "})();</script></body></html>")


class TestSweepWalls:
    # -- an unsigned 403 that Akamai's edge wrote ----------------------------
    def test_akamai_edge_403_is_named_from_the_server_header(self):
        v = classify(403, {"server": "AkamaiGHost", "content-type": HTML},
                     page("<title>Error Page</title>Oops!! Something went wrong."))
        assert v.blocked and v.vendor == "akamai" and v.reason == "http_403"

    def test_akamai_edge_403_is_named_from_its_entity_encoded_reference(self):
        v = classify(403, {"content-type": HTML, "mime-version": "1.0"}, AKAMAI_403)
        assert v.blocked and v.vendor == "akamai"

    def test_a_bare_403_stays_unsigned(self):
        v = classify(403, {"content-type": HTML, "server": "Varnish"},
                     page("<title>403 Forbidden</title><h1>Forbidden</h1>"))
        assert v.blocked and v.vendor is None

    def test_an_akamai_served_page_is_still_a_page(self):
        v = classify(200, {"server": "AkamaiGHost", "content-type": HTML}, page(prose()))
        assert v.ok

    def test_an_akamai_fronted_outage_is_not_a_challenge(self):
        v = classify(503, {"server": "AkamaiGHost", "content-type": HTML},
                     page("<h1>Service Unavailable</h1>"))
        assert not v.blocked and v.reason == "http_503"

    # -- Akamai Bot Manager's 200 challenge pages ----------------------------
    def test_akamai_behavioral_challenge_is_a_wall_not_a_thin_page(self):
        v = classify(200, {"content-type": HTML}, AKAMAI_BEHAVIORAL)
        assert v.blocked and v.vendor == "akamai" and v.reason == "widget:sec-if-cpt-container"
        assert visible_text(AKAMAI_BEHAVIORAL) == "Powered and protected by Privacy"

    def test_akamai_proof_of_work_challenge_is_a_wall(self):
        v = classify(200, {"content-type": HTML, "set-cookie": "sec_cpt=x; _abck=y"}, AKAMAI_CRYPTO)
        assert v.blocked and v.vendor == "akamai" and v.reason == "widget:sec-cpt-if"

    def test_a_real_page_that_mentions_the_challenge_ids_is_a_page(self):
        body = page(prose(40) + "<code>sec-if-cpt-container</code> <code>sec-cpt-if</code> "
                    "<code>window.gokuProps</code> <code>istlWasHere</code>")
        assert classify(200, {"content-type": HTML}, body).ok

    # -- AWS WAF -------------------------------------------------------------
    def test_aws_waf_challenge_page_is_a_wall(self):
        v = classify(202, {"content-type": HTML, "server": "CloudFront"}, AWS_WAF_CHALLENGE)
        assert v.blocked and v.vendor == "awswaf" and v.reason.startswith("widget:")

    @pytest.mark.parametrize("status,action", [(202, "challenge"), (405, "captcha")])
    def test_aws_waf_states_its_action_in_a_header(self, status, action):
        v = classify(status, {"content-type": HTML, "x-amzn-waf-action": action}, "<html></html>")
        assert v.blocked and v.vendor == "awswaf" and v.reason == f"waf_action:{action}"

    def test_an_empty_202_without_the_waf_is_just_empty(self):
        v = classify(202, {"content-type": HTML}, "<html><head><title></title></head><body></body></html>")
        assert not v.blocked and v.reason.startswith("too_thin")

    # -- a 429 that is a challenge, not a throttle ---------------------------
    def test_kasada_429_is_a_wall(self):
        v = classify(429, {"content-type": HTML, "x-kpsdk-ct": "0z22P8Gc", "x-kpsdk-r": "1-AA"}, KASADA_429)
        assert v.blocked and v.vendor == "kasada" and v.reason == "http_429_challenge"

    def test_kasada_429_is_named_from_the_body_alone(self):
        v = classify(429, {"content-type": HTML}, KASADA_429)
        assert v.blocked and v.vendor == "kasada"

    def test_perimeterx_429_captcha_is_a_wall(self):
        v = classify(429, {"content-type": HTML, "set-cookie": "_pxhd=abc; Path=/"}, PX_429)
        assert v.blocked and v.vendor == "perimeterx" and v.reason == "http_429_challenge"

    def test_akamai_fronted_captcha_429_is_a_wall_at_any_size(self):
        assert len(BOT_OR_NOT_429) > 2000
        v = classify(429, {"content-type": HTML, "set-cookie": "_abck=x; bm_sz=y"}, BOT_OR_NOT_429)
        assert v.blocked and v.vendor == "akamai" and v.reason == "http_429_challenge"

    def test_a_throttle_behind_a_cdn_is_still_a_throttle(self):
        for headers in ({"server": "cloudflare", "cf-ray": "8a1b-SEA", "retry-after": "30"},
                        {"set-cookie": "_abck=x"}, {"x-kpsdk-ct": "tok"}, {}):
            v = classify(429, {"content-type": HTML, **headers},
                         page("<title>Too Many Requests</title><h1>429 Too Many Requests</h1>"
                              "<p>You have sent too many requests. Please slow down and retry later.</p>"))
            assert not v.blocked and v.reason == "http_429", headers

    def test_cloudflare_rate_limit_notice_is_a_throttle(self):
        # Error 1015: the vendor is named and the title says "Access denied",
        # but nothing on the page can be solved.
        body = ("<html><head><title>Access denied | shop.example used Cloudflare to restrict access</title>"
                "<script>var captchaFallback=false;</script></head><body><h1>Error 1015</h1>"
                "<h2>You are being rate limited</h2><p>The owner of this website has banned you "
                "temporarily from accessing this website.</p><p>Ray ID: 8a1b2c3d4e5f</p></body></html>")
        v = classify(429, {"content-type": HTML, "server": "cloudflare", "cf-ray": "8a1b-SEA"}, body)
        assert not v.blocked and v.reason == "http_429" and v.vendor == "cloudflare"

    def test_a_challenge_title_alone_does_not_make_a_429_a_wall(self):
        v = classify(429, {"content-type": HTML, "server": "cloudflare"},
                     "<html><head><title>Just a moment...</title></head></html>")
        assert not v.blocked and v.reason == "http_429"

    def test_a_wordy_429_that_mentions_captcha_is_a_throttle(self):
        body = page("<h1>Rate limit exceeded</h1>" + prose(30) + " Solving a captcha will not help.")
        v = classify(429, {"content-type": HTML, "set-cookie": "_abck=x"}, body)
        assert not v.blocked and v.reason == "http_429"

    def test_a_kasada_protected_page_is_a_page(self):
        body = page(prose() + '<script src="/149e9513/ips.js"></script><script>window.KPSDK={}</script>')
        v = classify(200, {"content-type": HTML, "x-kpsdk-ct": "tok", "x-kpsdk-r": "1-AA"}, body)
        assert v.ok

    # -- amazon.com's robot page ---------------------------------------------
    def test_amazon_robot_503_is_a_wall(self):
        v = classify(503, {"content-type": HTML, "server": "Server"}, AMAZON_503)
        assert v.blocked and v.vendor == "amazon" and v.reason == "http_503_challenge"

    def test_amazon_robot_page_served_200_is_a_wall(self):
        v = classify(200, {"content-type": HTML}, AMAZON_503.replace("Sorry! Something went wrong!", "Amazon.com"))
        assert v.blocked and v.vendor == "amazon"

    def test_a_plain_503_is_an_outage(self):
        v = classify(503, {"content-type": HTML}, page("<title>Sorry! Something went wrong!</title>"))
        assert not v.blocked and v.reason == "http_503"

    # -- F5 (Shape) interstitial ---------------------------------------------
    def test_f5_interstitial_is_a_wall(self):
        v = classify(200, {"content-type": HTML}, F5_INTERSTITIAL)
        assert v.blocked and v.vendor == "f5" and v.text_len == 0

    # -- names only ----------------------------------------------------------
    def test_new_vendor_names(self):
        assert identify_vendor({"x-kpsdk-ct": "t"}) == "kasada"
        assert identify_vendor({"set-cookie": "KP_UIDz=abc; Path=/"}) == "kasada"
        assert identify_vendor({"x-amzn-waf-action": "challenge"}) == "awswaf"
        assert identify_vendor({"set-cookie": "aws-waf-token=abc"}) == "awswaf"
        assert identify_vendor({"server": "AkamaiNetStorage"}) == "akamai"
        assert identify_vendor({"server": "nginx", "akamai-grn": "0.1.2.3"}) is None

    # -- a branded Cloudflare challenge read through a browser ----------------
    BRANDED_CF = ('<!doctype html><html lang="en"><head><title>One moment, please…</title>'
                  '<meta http-equiv="refresh" content="360"></head><body><div class="wrapper">'
                  "<h1>One moment, please…</h1><p>We must verify your session before you can proceed</p>"
                  '<p>Need help? Contact our <a href="/support">support team</a>.</p>'
                  "<p>Ray ID: a64faf361aedb097</p></div></body></html>" + " " * 600)

    def test_branded_cloudflare_challenge_under_a_200_is_a_wall(self):
        assert len(visible_text(self.BRANDED_CF)) >= 120  # long enough to have read as a page
        v = classify(200, {"content-type": HTML}, self.BRANDED_CF)
        assert v.blocked and v.reason.startswith("marker:we must verify your session")

    def test_an_article_quoting_that_sentence_is_a_page(self):
        body = page(prose(40) + " The page said: We must verify your session before you can proceed.")
        assert classify(200, {"content-type": HTML}, body).ok

    def test_cloudflare_is_named_from_a_small_challenge_body(self):
        body = ("<html><head><title>Just a moment...</title></head><body>"
                "<script>window._cf_chl_opt={cvId:'3'};</script></body></html>")
        v = classify(403, {"content-type": HTML}, body)
        assert v.blocked and v.vendor == "cloudflare"
