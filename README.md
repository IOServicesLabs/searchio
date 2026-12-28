# searchio

searchio is a tool for search, page reading, and product lookup. Use it from
the command line, from Python, or over HTTP. Use it as a person or as an AI
agent. Search and reading need no API key.

## Quick start for AI agents

An AI agent can set up searchio for its user in one pass. Follow these
steps in order. Stop when the verify step passes.

**1. Use Docker when Docker runs.** Try:

```bash
docker run -i --rm ghcr.io/ioserviceslabs/searchio-mcp
```

The image holds the full system: fetch ladder, Rust engine sidecar, and
a Chromium for the challenge tier. No other install step. Go to step 3.

**2. No Docker: install from source.** Needs Python 3.10 or newer.

```bash
pip install "searchio[mcp]"
curl -fsSL https://raw.githubusercontent.com/IOServicesLabs/searchio-engine/main/scripts/install.sh | sh
```

The pip command installs the searchio package with the MCP server from
PyPI. The curl command adds the Rust engine sidecar at
~/.searchio/bin/se-serve (linux, macOS, Windows with Git Bash). The
sidecar is the fast tier-2 backend. It is optional but recommended.
For the latest development build use
`pip install "searchio[mcp] @ git+https://github.com/IOServicesLabs/searchio"`.

**3. Add the MCP server to the client.** Claude Desktop and Cursor use
this config shape.

Docker:

```json
{
  "mcpServers": {
    "searchio": {
      "command": "docker",
      "args": ["run", "-i", "--rm", "ghcr.io/ioserviceslabs/searchio-mcp"]
    }
  }
}
```

Source install:

```json
{
  "mcpServers": {
    "searchio": { "command": "searchio-mcp" }
  }
}
```

**4. Verify.** Restart the client. Ask: "Use searchio to search the web
for the current time in Tokyo." Real results mean the setup works. An
error about a missing command means the config points at a path that
does not exist; fix the config and retry.

Note. `npx @ioserviceslabs/searchio-mcp` also works as the client
command in step 3. The launcher starts the Docker image when Docker
runs. Without Docker it starts the local install from step 2.
## 1. Install

You need Python 3.10 or newer.

**Path A -- pip (one command):**

```bash
pip install "searchio[mcp]"
searchio-mcp        # MCP server on stdio, ready for an LLM client
```

`searchio doctor` checks the install. The Rust engine sidecar is
optional. Install it with the curl command in the quick start, step 2.

```
```

**Path B -- Docker (no Python needed):**

```bash
docker run -i --rm ghcr.io/ioserviceslabs/searchio-mcp              # stdio MCP
docker run -p 8080:8080 ghcr.io/ioserviceslabs/searchio-mcp \
  searchio-mcp --transport sse --host 0.0.0.0 --port 8080
```

No prebuilt image for your platform? Build from source:

```bash
docker build -t searchio https://github.com/IOServicesLabs/searchio.git
```

The image holds the full ladder: the Python tiers, the Rust engine sidecar,
and a Chromium for the challenge tier. State (clearance, sessions) persists
in a volume at `/root/.searchio`:

```bash
docker run -i --rm -v searchio-state:/root/.searchio ghcr.io/ioserviceslabs/searchio-mcp
```

**Path C -- from source:**

```bash
git clone https://github.com/IOServicesLabs/searchio.git
cd searchio
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -e '.[mcp]'
searchio doctor
```

`searchio doctor` shows which fetch tiers work on your machine. Tier 0 is
plain HTTP. Tier 1 adds TLS impersonation. Tier 2 adds a real browser for
pages that block bots. Tier 2 starts on its own the first time it is needed.

### The engine tier (optional, recommended)

Tier 2 uses the Rust [searchio-engine](
https://github.com/IOServicesLabs/searchio-engine) sidecar when a `se-serve`
binary is present. It boots in milliseconds and has no Chromium. The Docker
image includes it. On a host install, one command adds it:

```bash
curl -fsSL https://raw.githubusercontent.com/IOServicesLabs/searchio-engine/main/scripts/install.sh | sh
```

The installer drops the binary at `~/.searchio/bin/se-serve` and searchio
finds it on its own. You can also set `SEARCHIO_ENGINE_BIN` to any binary.

### MCP client setup

Point any MCP client at the server:

```json
{
  "mcpServers": {
    "searchio": {
      "command": "searchio-mcp"
    }
  }
}
```

With Docker, use `"command": "docker", "args": ["run", "-i", "--rm", "searchio"]`.

No Python at all? The npm wrapper picks a backend for you (Docker when
present, else a local install):

```json
{
  "mcpServers": {
    "searchio": {
      "command": "npx",
      "args": ["-y", "@ioserviceslabs/searchio-mcp"]
    }
  }
}
```

## 2. Search

```bash
searchio search "best noise cancelling headphones 2026"
searchio search "rust async runtime comparison" --intent code
searchio search "artemis mission" --domains nasa.gov
searchio search "heat pump retrofit" --k 20 --json
```

You can set an intent: `web` (default), `news`, `video`, `shopping`,
`academic`, `code`, `forum`, `reference`, `local`. You can also put
`site:nasa.gov` in the query.

## 3. Read a page

```bash
searchio read https://example.com/some/article
searchio read https://example.com/paper.pdf --chars 20000
```

The command prints the readable text. It climbs walls, bot checks, and
JavaScript-only pages on its own. If a page cannot be read, you get a clear
reason. You do not get an empty page.

## 4. Products and listings

```bash
searchio items "sony wh-1000xm5"                    # one row per product across retailers
searchio items "dyson v15" --domains bestbuy.com --json
searchio marketplace "ford f-150" --city seattle    # Facebook Marketplace, browser-backed
```

### 4.1 Deep search of a listing site

A read of a listing search shows the first page only. It also trusts the
filters in the URL. Deep search reads the whole search and checks it.

It does four things in one command:

1. It reads the result list page by page. Each listing appears one time.
2. It reads the page's own data to see which filters the site applied. It
   names each filter that the site did not apply.
3. It opens the pages of the top rows. It compares price, availability,
   capacity and rating with the search row.
4. It prints the rows in order. Each opened row has a confidence note.

Search a site that has a query builder (`airbnb` for stays, `zillow` for
homes for sale):

```bash
searchio deep airbnb --place "Chattanooga, TN" --checkin 2026-12-12 \
  --checkout 2026-12-19 --guests 4 --max-price 2000
searchio deep zillow --place "Austin, TX" --max-price 500000 --bedrooms 3 --pages 2
```

With dates, `--max-price` is the total for the stay.

Search with a URL from any listing site. The filters in the URL are checked:

```bash
searchio deep "https://www.example.com/search?city=austin&max_price=500000"
```

Set the limits:

| Option | Default | Meaning |
|---|---|---|
| `--pages` | `3` | Result pages to read (1 to 20) |
| `--rows` | `60` | Stop after this many rows (1 to 500) |
| `--detail` | `3` | Top rows whose own page is opened (0 to 10) |
| `--sort` | `price` | `price`, `rating`, or `relevance` (the order of the site) |
| `--render` | `auto` | `auto`, `always`, or `never`: open detail pages in the browser |
| `--param key=value` | none | One more filter of the site. It is checked too |
| `--url-only` | off | Print the URL that the builder makes. Fetch nothing |
| `--json` | off | Print the full result as JSON |

Read the result:

- `Pages` shows the rows from each page and how the next page was found.
- `Filters` shows each filter as `applied`, `differs`, `not_applied` or
  `unverified`. `unverified` means that the page has no filter data to check.
- A row has the title, the price, the rating, key facts and the link.
- Below an opened row, `confirmed` lists what its page agrees with,
  `differs` lists what its page says differently, and `not shown` lists
  what its page does not show.

A site with no builder gets a clear answer and no guessed URL. Give the
search URL of the site. Or fill the search form of the site with the form
tools in section 11, then give the URL of the result page.

A detail page that shows its price only in the browser is read one more
time in the browser. This needs `SEARCHIO_MAX_TIER=2`. Deep search waits two
seconds between result pages and opens two detail pages at a time.

For an AI agent, use the MCP tool `deep_search` or the HTTP route
`POST /deep`. From Python:

```python
res = await eng.deep_search(
    site="airbnb",
    query={"place": "Chattanooga, TN", "checkin": "2026-12-12",
           "checkout": "2026-12-19", "guests": 4, "max_price": 2000},
    max_pages=2, detail=3,
)
print(res["total_reported"], len(res["rows"]), res["filters"]["not_applied"])
for row in res["rows"][:3]:
    print(row["rank"], row["title"], row["price"], row["url"], row["confidence"])
```

## 5. Research with an AI swarm

This part costs money. Set one key:

```bash
set ANTHROPIC_API_KEY=...            # Windows
# export ANTHROPIC_API_KEY=...       # macOS / Linux
searchio research "What changed in the EU battery regulation this year, and who is affected?"
```

To use DeepSeek instead, set `SEARCHIO_LLM_PROVIDER=deepseek` and
`DEEPSEEK_API_KEY=...`. The answer comes back with findings. Each finding
cites pages the workers read.

## 6. Run it as an MCP server

searchio is also an MCP (Model Context Protocol) server. AI agents call it
over MCP. The same tools that the CLI uses are available to the agent.

Install the MCP extra:

```bash
pip install -e '.[mcp]'
```

Start the server over stdio:

```bash
searchio mcp
# or
python -m searchio.mcp
```

Start the server over HTTP:

```bash
searchio mcp --transport streamable-http --host 127.0.0.1 --port 8080 --path /mcp
```

### 6.1 MCP tools

The server has these tools:

| Tool | What it does |
|---|---|
| `search` | Fused, ranked web search across keyless providers. |
| `search_items` | Product listings with prices, merged across retailers. |
| `search_local` | Facebook Marketplace classifieds near a city (browser-backed). |
| `youtube_transcript` | Caption transcript of one YouTube video: timed segments + full text. |
| `read_url` | Read one URL through the blocking-resistant ladder. Returns markdown. |
| `deep_search` | Read a listing search page by page, check its filters, open the top rows (see 4.1). |
| `research` | Run the multi-step research swarm on a question (needs an LLM key). |
| `stats` | Ladder and provider health (per-domain learned tiers, block rates). |
| `session_pool` | The warm session pool: counts and each session's use. Can warm new sessions (see 10). |
| `form_inspect`, `form_fill`, `form_fill_many`, `form_close` | Read, fill and submit web forms (see 11). Off until `SEARCHIO_FORMS_ENABLED=1`. |
| `site_login` | Sign in to a site that you listed, or open the by-hand window (see 11.1). Takes a site name, never a password. |
| `flow` | List, show, replay and repair recorded flows (see 11.2). Off until `SEARCHIO_FLOWS_ENABLED=1`. |

The server also has one resource: `searchio://health` returns service health
as a small JSON object.

### 6.2 Payment for search and research (x402)

The MCP server has a payment gate. It uses the x402 shape. When the gate is
on, a billable tool returns a 402 (Payment Required) with an `X-Payment`
challenge until the caller pays.

Set the gate with `SEARCHIO_MCP_PAYMENT`:

| Value | Result |
|---|---|
| `` (empty, default) | Gate open. Nothing is charged. For local and dev use. |
| `static:<token>` | The caller must send `Authorization: Bearer <token>`. Without it the tool returns a 402 + X-Payment challenge. |

This is the shape a real verifier uses. It has no ledger. When you host the
server for others, put a real x402 verifier in front. The verifier checks
payment, then the tool runs. This is how searchio is hosted next to SwarmIO
for search and research credits.

## 7. Run it as an HTTP server

```bash
searchio serve --port 8080
```

| Endpoint | What it does |
|---|---|
| `GET /search?q=...&intent=web&k=10&domains=a.com,b.org&freshness=week&locale=de-DE` | Search results |
| `GET /read?url=...&session=me` | Readable text of one page |
| `GET /items?q=...&domains=...` | Product listings merged per product |
| `GET /marketplace?q=...&city=seattle` | Facebook Marketplace listings |
| `GET /transcript?url=...&lang=en` | YouTube caption transcript (400 not-a-video · 404 no captions · 451 refused) |
| `POST /deep` `{"site": "airbnb", "query": {...}}` or `{"url": "..."}` | Deep search of a listing site (see 4.1). `GET /deep/url?site=...&place=...` builds the URL only |
| `POST /research` `{"question": "..."}` | The AI research swarm |
| `GET /pool`, `POST /pool/warm?count=2` | The warm session pool (see 10) |
| `POST /form/inspect`, `/form/fill`, `/form/batch`, `/form/close` | Web forms (see 11). 403 until `SEARCHIO_FORMS_ENABLED=1` |
| `POST /login` `{"site": "example.com"}`, `GET /login/status?site=...` | Sign in to a listed site (see 11.1). No password in or out |
| `GET /flows`, `GET /flows/{name}`, `POST /flows/{name}/run` `{"values": {...}}` | Recorded flows (see 11.2). 403 until `SEARCHIO_FLOWS_ENABLED=1` |
| `GET /providers`, `GET /stats`, `GET /healthz` | Status |

Errors are honest status codes: 422 for a bad request, 400 for a target the
policy refuses, 451 for a page blocked by an anti-bot wall, 502 or 503 when
providers failed or are all cooling down after failures. A search answer
lists `providers_used`, `providers_failed` and `providers_skipped` (breakers
open, with the cooldown left).

If several people or agents share one server, give each its own `session` on
`/read`. Then cookies from one never ride along on another's requests.

## 8. Run it in Docker

The Dockerfile in this repo builds the full ladder: Python tiers, the Rust
engine sidecar, and a Chromium for the challenge tier. See Path B in section
1 for the build and run commands. `docker compose up` does the same with the
state volume wired up.

Inside the container, tier 2 is the engine sidecar first; the patchright
Chromium takes the pages that need a real browser (the challenge tier).
Cache, learned per-domain tiers, and clearance cookies live in the
`searchio-state` volume, so they survive restarts. Keys for the research
swarm go in as environment variables, the same names as in section 12.

The warm session pool (section 10) runs in the container as it does on a
desktop. Every command in the image runs on a virtual display, so the
browsers are real, headed browsers. For a hosted server:

```bash
docker run -d -p 8080:8080 --shm-size=1g -m 4g \
  -v searchio-state:/root/.searchio \
  ghcr.io/ioserviceslabs/searchio-mcp searchio serve --host 0.0.0.0 --port 8080
curl http://127.0.0.1:8080/pool        # the sessions and their state
```

- Mount the state volume. Without it, each new container warms five new
  sessions and loses them when it stops.
- Use one container for each state volume.
- Give the container 4 GB of memory. In the image, two sessions warm at the
  same time (`SEARCHIO_WARM_POOL_PARALLEL=2`), and a full pool takes about
  five minutes.
- Stop the container with `docker stop -t 60`. The server then has time to
  close its browsers, and they write their cookies to the volume.
- A session survives a restart, a `docker stop`, and a `docker kill`. The
  pool removes the lock a dead browser left in a profile.
- A short-lived stdio container (`docker run -i --rm`) has little use for a
  pool. Set `-e SEARCHIO_WARM_POOL_SIZE=0` there, or mount the volume.
- Build note: the browser script comes from the SwarmIO repo. While that
  repo is private, pass a token that can read it as the build secret
  `swarm_token`. Strict builds fail when the script or its kernel is absent;
  an intentional browserless build requires `--build-arg REQUIRE_BROWSER_SIDECAR=0`.

## 9. Use it from Python

```python
import asyncio
from searchio.engine import Engine

async def main():
    eng = Engine()
    res = await eng.search("lithium iron phosphate battery lifespan", intent="web", k=5)
    for doc in res.docs:
        print(doc.title, doc.url)

    doc = await eng.read("https://example.com/article")
    print(doc.text[:500])

    items = await eng.find_items("sony wh-1000xm5")
    for it in items:
        print(it.title, it.price, it.url)

    await eng.close()

asyncio.run(main())
```

## 10. Warm browser sessions

Some sites refuse a browser that has no history. A warm session is a
separate browser profile. It has its own cookies, its own storage, and its
own tracking ids. searchio builds each profile in a real, headed browser: it
opens ordinary sites (search, news, video, shopping) in a few tabs, accepts
the cookie banner, scrolls, follows a link, and closes. When an anti-bot wall
refuses a read, searchio reads the page again on a warm session.

The pool is on by default and keeps 5 sessions. `searchio serve` and
`searchio mcp` fill it in the background when they start. You do not start
anything else. The servers warm three new sessions at a time, so a full pool
takes about three minutes. They warm a session again after 48 hours. They
retire a session after 30 days or 400 uses, and make a new one. When reads
find no free session, the pool adds one, up to `SEARCHIO_WARM_POOL_MAX`.

Each session is a browser profile of about 80 MB on disk. One browser stays
running for the next read; the others start when a read needs them. To
change the size, or to turn the pool off:

```bash
set SEARCHIO_WARM_POOL_SIZE=10           # Windows; 0 turns the pool off
# export SEARCHIO_WARM_POOL_SIZE=10      # macOS / Linux
```

To build or check sessions by hand:

```bash
searchio warm                      # fill the pool to its size
searchio warm --count 2            # make and warm two more sessions
searchio warm --status             # one row per session: age, uses, passes, walls
searchio warm --watch              # keep the pool full until Ctrl-C
searchio warm --retire ws-1a2b3c4d # delete one session and its profile
```

A quick warm takes about one minute and visits 6 to 8 sites. `--mode full`
visits more sites and takes longer. The browser window stays off screen;
`--visible` shows it.

How a read uses the pool:

1. The read climbs the tiers as before. A page that answers costs nothing
   extra.
2. A wall from an anti-bot vendor (DataDome, Cloudflare, Akamai, PerimeterX)
   refuses every tier. searchio then takes one warm session and reads the
   page in its browser.
3. If the site refuses that session too, searchio tries one more session.
   The refused session stays away from that site for six hours.
4. A burned session is deleted. A session is burned when a site refuses it
   and lets another session through, or when two sites in a row refuse it.
   The pool closes its browser, deletes its profile, and warms a new session
   in its place as soon as the pace allows (see "Pace" below).
   `SEARCHIO_WARM_POOL_BURNED=rest` rests the session
   for six hours instead.
5. A site that refuses three sessions and lets none through judges the
   address, not the session. Its walls burn no session, and reads of that
   site stop using the pool for six hours.
6. A session that got through a site is the first choice for that site the
   next time.
7. If the session earned a clearance cookie, the fast tiers replay it. The
   next reads of that site do not need a browser at all.

The pool learns which sites need it:

- A site that only a warm session got through goes on a list. The list is
  kept on disk with the pool.
- The next read of that site opens on a warm session at once. It does not
  meet the wall first, in this process or in a new one.
- The servers have each session read the front page of the listed sites
  ahead of need, one visit at a time. `SEARCHIO_WARM_POOL_PRIME` is the
  number of sites kept ready this way (default 8; 0 stops the visits).
- A refusal on such a visit does not count against the session. The session
  stays away from that site for six hours. Nothing else changes.
- A site gets one such visit in five minutes
  (`SEARCHIO_WARM_POOL_PRIME_GAP_S`). A site that refuses two visits in a row
  gets no visit for six hours.
- A site leaves the list 14 days after its last such read.
- `searchio warm --status` shows the list.

Pace. A warm is real traffic from your address to common sites. Those sites
count visitors for each address. Too many warms in one evening make them
refuse the address. The servers pace the warms for that reason:

- The first 6 new sessions in an hour warm with no wait
  (`SEARCHIO_WARM_POOL_WARM_BURST`). This fills a pool of 5 at once and
  replaces a burned session at once.
- After that, a warm starts 5 minutes after the warm before it
  (`SEARCHIO_WARM_POOL_WARM_GAP_S`).
- There are at most 8 warms in an hour and 24 in a day
  (`SEARCHIO_WARM_POOL_WARMS_PER_HOUR`, `SEARCHIO_WARM_POOL_WARMS_PER_DAY`).
  The value 0 removes a limit.
- The pool records how many sites loaded and how many refused in each warm.
  When a third of the sites refuse, the pool slows down: one warm at a time,
  15 minutes apart. When more than half refuse, the gap is 60 minutes and
  the pool does not refresh sessions. `searchio warm --status` says so.
- A site that refused a warm is left out of the next warms for about six
  hours. The next session visits other sites.
- The pace is kept on disk with the pool. A restart does not reset it.
- `searchio warm` on the command line is your own decision and does not
  wait. It still counts in the hour and the day.

Proxies. With proxies each session leaves from its own address, and each
address has its own pace. To set proxies:

1. Write each proxy as a URL: `http://user:password@host:port`. The schemes
   `http`, `https`, `socks5` and `socks5h` are accepted.
2. Put the URLs in a JSON list.
3. Set `SEARCHIO_WARM_POOL_PROXIES` to that list.
4. Start the server again.
5. Run `searchio warm --status`. Make sure that each proxy shows as one
   egress.

```bash
# Windows
set SEARCHIO_WARM_POOL_PROXIES=["http://user:pw@198.51.100.7:8080","socks5://198.51.100.8:1080"]
# macOS / Linux
export SEARCHIO_WARM_POOL_PROXIES='["http://user:pw@198.51.100.7:8080","socks5://198.51.100.8:1080"]'
```

- The pool ignores an entry that is not a proxy URL. The status gives the
  number of ignored entries. Correct the entry and start the server again.
- A new session takes the proxy that has the fewest sessions.
- The status shows a proxy as a short label, for example `px-3f9a12c4`. It
  never shows the URL or the password.
- A proxy that fails three times in a row gets no new session for six
  hours. The status reports it as resting.
- When no proxy can be used, the pool makes no new session. It does not
  fall back to your own address.
- A session keeps its proxy for its whole life. To move the sessions to new
  proxies, retire them (`searchio warm --retire`).
- Use at least one proxy for every two or three sessions. Sessions that
  share a proxy share its pace.

History. The pool keeps a daily log for 90 days: sessions made, warms that
worked and failed, sites loaded and refused, leases, passes, blocks, burns
and retirements. The status shows today and the last 7 days, with the burn
rate and the pass rate.

Good to know:

- A session has its own profile. It does not have its own IP address. A
  wall that judges the address is not passed by a new profile. To give each
  session its own exit, set proxies (see "Proxies" above). A proxy also
  gives the warms of that session an address of their own.
- The pool needs the Chromium browser tier. `searchio doctor` shows whether
  the pool is ready and how many sessions it holds.
- The profiles live in `warm-pool` under the state directory.
- No session holds a login. A warm session is an anonymous visitor with a
  history.
- `SEARCHIO_WARM_POOL_RESCUE=any` uses the pool for every block, not only
  the ones a vendor signed. `off` keeps the pool for form tools only.

## 11. Fill forms

searchio can fill and submit a web form in one step. Use it to test a form
(QA) or to enter many records (data entry). It runs in the real browser.
You name a field by its label, its name, its id, or its placeholder.

First look at the form:

```bash
searchio form inspect https://example.com/signup
```

The command lists each form, each field (label, type, options, required),
and each submit button.

Fill it. Nothing is sent until you add `--submit`:

```bash
searchio form fill https://example.com/signup \
  --set "Email=ada@example.com" --set "Full name=Ada Lovelace" \
  --set "Plan=Pro" --set "Accept terms=true"
```

Fill it, submit it, and check the result:

```bash
searchio form fill https://example.com/signup \
  --set "Email=ada@example.com" --set "Full name=Ada Lovelace" \
  --submit --expect-text "Welcome" --expect-url welcome --no-errors \
  --screenshot signup.png
```

The exit code is 1 when a field could not be set, when the page shows a
validation error you ruled out, or when a check fails. That makes one
command a test step.

Enter many records. Each row of the file is one submit:

```bash
searchio form batch https://example.com/contacts/new contacts.csv
searchio form batch https://example.com/contacts/new contacts.json --keep-going
```

The CSV header row names the fields. A JSON file holds a list of objects.
The run stops at the first row that fails, unless you add `--keep-going`.

Rules the form tools follow:

- A form is submitted only when every named field was set and no required
  field is empty.
- A field name that matches two fields is not guessed. The reply lists the
  matches; use the `ref` from `inspect` instead.
- Password values are never printed or returned.
- A CAPTCHA is reported, never solved.
- `--mode human` types with a person's timing. The default `fast` sets all
  fields in one step.
- `--warm` runs the form on a warm session from section 10.

For an AI agent, the same steps are the MCP tools `form_inspect`,
`form_fill`, `form_fill_many` and `form_close`, and the HTTP routes under
`/form/`. An agent reads the fields with one call and fills them with one
more. These tools change things on other sites, so they are off until you
set `SEARCHIO_FORMS_ENABLED=1`. `SEARCHIO_FORMS_ALLOW_DOMAINS` (a JSON list)
limits them to the sites you name. The research swarm never gets them: it
reads pages that strangers wrote.

From Python:

```python
res = await eng.form_fill(
    {"Email": "ada@example.com", "Plan": "Pro"},
    url="https://example.com/signup",
    submit=True,
    expect={"text_contains": ["Welcome"], "no_errors": True},
)
print(res["submitted"], res.get("expect_ok"), res["errors"])
```

### 11.1 Sign in to a site

searchio can sign in to a site and read pages as your account. It types a
password only on sites that you list.

List a site:

```bash
searchio login add example.com --user me@example.com
```

1. Type the password when the command asks. The terminal does not show it.
2. Add `--totp` when the account uses an authenticator app. The command then
   asks for the TOTP secret.
3. Add `--url` when the login page is not linked from the home page.

Then read the site as usual. The first read that comes back logged out signs
in, saves the session, and reads the page again. Later reads use the saved
session.

```bash
searchio login run example.com      # sign in now
searchio login manage               # interactive table: add, edit, sign in, remove
searchio login status               # listed sites and saved sessions
searchio login list                 # site and user name, never a password
searchio login logout example.com   # forget the session
searchio login remove example.com   # forget the entry too
```

The interactive table shows the user name, source, session age and sign-in
state. It never shows a password or TOTP secret. Use `a` to add, `e` to edit,
`s` to sign in, `o` to open a visible browser, `l` to log out, `d` to remove,
`x` to encrypt or decrypt, and `q` to quit. Entries from environment variables
are read-only in the table.

Some sign-ins need a person: a CAPTCHA, a code by mail, a "confirm that it
is you" page. searchio stops there and tells you. Sign in by hand:

```bash
searchio login open example.com
```

1. A browser window opens on the site.
2. Sign in.
3. Wait until the window closes, or press Enter in the terminal.

`login open` works for any site, listed or not. It needs a display.

Rules that searchio keeps:

- It sends a password one time. After a refusal it does not try again. After
  two refusals in a row it locks the site until you change the entry.
- It signs in by itself at most one time per site in 15 minutes.
- A password never goes into a tool result, an error or a log. The MCP tool
  `site_login` and the HTTP routes `POST /login` and `GET /login/status` take
  a site name only.
- The secrets file `logins.json` is plaintext by default. searchio applies
  owner-only permissions where the OS allows. The CLI reports failed or
  unverified permission restrictions. Enable encryption with
  `searchio login encrypt`.
- Environment entries are also supported: `SEARCHIO_LOGIN_EXAMPLE_COM_USER`,
  `..._PASSWORD` and `..._TOTP_SECRET`.

#### Encrypt the login store

Encryption is optional. Turn it on after you add a login, or before the first
one:

```bash
searchio login encrypt
```

1. searchio creates a random 256-bit key.
2. The key goes into your operating system's credential vault. This is Windows
   Credential Manager, macOS Keychain, or a Linux Secret Service vault.
3. AES-256-GCM encrypts the whole file. Site names and user names are encrypted
   too.
4. Later `login add`, `login remove` and TUI edits keep the file encrypted.

A server or a container may not have an OS vault. Give it a key instead:

```bash
# POSIX shell
export SEARCHIO_LOGIN_KEY="$(searchio login key)"
searchio login encrypt
```

```powershell
# PowerShell
$env:SEARCHIO_LOGIN_KEY = searchio login key
searchio login encrypt
```

Keep that key in a secret manager. Mount it into every container that must read
the file. Do not put it in `logins.json`, a browser environment, or a commit.
The browser sidecar does not inherit it. A lost key makes the encrypted entries
unrecoverable. A wrong or missing key locks the store; searchio will not
overwrite it.

Use `searchio login decrypt` to return to plaintext. searchio applies owner-only
permissions where the OS allows and reports a restriction failure. The key stays
in the vault for later use.

Encryption has these limits:

- The OS vault limits key access to your OS account. Another process running as
  the same account may be able to ask for the key. The vault cannot restrict it
  to the searchio process only.
- Anyone who obtains `SEARCHIO_LOGIN_KEY` can decrypt the file.
- Saved browser sessions are separate owner-only files. A session cookie can be
  as useful as a password until the site ends it.
- Encryption does not erase old plaintext copies in backups or on storage.

The store format, the probes, every result and what is and is not protected
are described in this section.

From Python:

```python
res = await eng.login("example.com")             # or by_hand=True
print(res["ok"], res["method"], res["reason"], res["next"])
page = await eng.read("https://example.com/account")
```

### 11.2 Record a flow once, replay it

Some tasks take many steps: a site search, a form on three pages, a sign-in
with a code. Do the task one time in a browser window. searchio saves the
steps as a flow. An agent or a script replays the flow later with other
values.

Record a search of a site:

```bash
searchio record shop-search https://shop.example.com/search
```

1. A browser window opens on the page.
2. Type `widget` into the search box.
3. Press Enter.
4. Wait for the results page.
5. Close the window, or press Enter in the terminal.

The command prints what it saved:

```text
saved shop-search: 3 steps  ~/.searchio/flows/shop-search.json
  parameter query (default 'widget')
```

Replay it with a different query:

```bash
searchio flow run shop-search --set "query=steel bolt"
```

The result has the last page as text, or as rows with prices when the page
is a list. It also says which locator found each element.

```bash
searchio flow list                    # the saved flows
searchio flow show shop-search        # numbered steps and their locators
searchio flow run shop-search --warm  # on a warm session from section 10
searchio flow run shop-search --visible   # watch the replay in a window
searchio flow delete shop-search
```

What the recording keeps:

- Each step has several locators: role and name, label, `name`, `id`, test
  id, visible text, and a short CSS path last. A replay tries them in that
  order. A site redesign that renames the ids does not break the flow.
- Text that you type becomes a parameter. The text that you typed is its
  default. `--keep-values` keeps the text as it is.
- A password or a one-time code is never saved. The flow holds `{{password}}`
  and `{{totp}}` in their place. A user name on a sign-in form becomes
  `{{username}}`.
- The flow is a JSON file. You can edit it by hand.

A replay stops when the page is not the page that you recorded: a CAPTCHA, a
different URL, a missing button. The result names the step, what the step
expected, and the fields and buttons that the page shows. It does not guess.

Give a secret at replay time. It is typed into the page and is not printed:

```bash
searchio flow run shop-login --set username=me@example.com --secret password
```

1. The command asks for the password. The terminal does not show it.
2. Use `--secret password=SHOP_PW` to read the environment variable `SHOP_PW`.
3. Without `--secret`, searchio reads `SEARCHIO_FLOW_SECRET_PASSWORD`.

From Python:

```python
await eng.flow_record("shop-search", "https://shop.example.com/search")
res = await eng.flow_run("shop-search", {"query": "steel bolt"})
print(res["ok"], res["url"], res.get("rows") or res["text"])
if not res["ok"]:
    print(res["failed_step"], res["reason"], res["page"]["fields"])
    eng.flow_patch("shop-search", res["failed_step"], locators=["name=q"])
```

For an AI agent, the MCP tool `flow` lists, shows, replays and repairs flows
(`action`: `list`, `show`, `run`, `patch`). The HTTP routes are `GET /flows`,
`GET /flows/{name}` and `POST /flows/{name}/run`. Both are off until you set
`SEARCHIO_FLOWS_ENABLED=1`. Recording needs a person and a display, so only
the command line and Python can record.

Limits: a flow does not record drag and drop, drawing on a canvas, a file
upload, or a frame from another site. A step in a closed shadow root or in a
pop-up window is not recorded.

## 12. Settings

Everything is an environment variable with the `SEARCHIO_` prefix, or a line
in a `.env` file next to where you run it. The ones people change most:

| Variable | Default | Meaning |
|---|---|---|
| `SEARCHIO_MAX_TIER` | `2` | `0` HTTP only, `1` adds TLS impersonation, `2` adds the browser |
| `SEARCHIO_ROBOTS_POLICY` | `warn` | `enforce`, `warn`, or `off` |
| `SEARCHIO_PROXY` | none | Proxy URL for the HTTP tiers |
| `SEARCHIO_FACEBOOK_CITY` | none | Default city for Marketplace searches |
| `SEARCHIO_CACHE_ENABLED` | `true` | Cache fetched pages for an hour |
| `SEARCHIO_STATE_DIR` | `~/.searchio` | Where cache, profiles and clearance cookies live |
| `SEARCHIO_MCP_PAYMENT` | `` | MCP payment gate (see 6.2) |
| `SEARCHIO_MCP_BEARER` | none | Bearer token the MCP gate checks |
| `SEARCHIO_WARM_POOL_SIZE` | `5` | Warm browser sessions to keep ready. `0` turns the pool off (see 10) |
| `SEARCHIO_WARM_POOL_PRIME` | `8` | Learned sites that each session visits ahead of need. `0` stops the visits |
| `SEARCHIO_WARM_POOL_PARALLEL` | `3` | New sessions the servers warm at the same time |
| `SEARCHIO_WARM_POOL_BURNED` | `retire` | `retire` deletes a burned session and warms a new one. `rest` rests it for six hours |
| `SEARCHIO_WARM_POOL_MAX_BLOCKS` | `2` | Refusals in a row that burn a session |
| `SEARCHIO_WARM_POOL_MAX` | `0` | Ceiling when demand grows the pool. `0` means the size |
| `SEARCHIO_WARM_POOL_MODE` | `quick` | `quick` (about a minute) or `full` warm |
| `SEARCHIO_WARM_POOL_PROXIES` | none | JSON list of proxy URLs, one per session in turn |
| `SEARCHIO_WARM_POOL_RESCUE` | `vendor` | `vendor`, `any`, or `off` |
| `SEARCHIO_FORMS_ENABLED` | `false` | Form tools on the MCP and HTTP servers (see 11) |
| `SEARCHIO_FORMS_ALLOW_DOMAINS` | none | JSON list of sites the form tools may open |
| `SEARCHIO_LOGIN_AUTO` | `true` | Sign in by itself when a read of a listed site is logged out (see 11.1) |
| `SEARCHIO_LOGIN_RELOGIN_INTERVAL_S` | `900` | Shortest time between two automatic sign-ins to one site |
| `SEARCHIO_LOGIN_SESSION_MAX_AGE_S` | `0` | Sign in again when a saved session is older than this. `0` means only when the site logs out |
| `SEARCHIO_LOGIN_TIMEOUT_S` | `180` | Time limit of one scripted sign-in |
| `SEARCHIO_FLOWS_ENABLED` | `false` | The `flow` tool on the MCP server and the `/flows` routes (see 11.2) |
| `SEARCHIO_FLOWS_DIR` | `<state dir>/flows` | Folder of the flow files |
| `SEARCHIO_FLOWS_STEP_WAIT_MS` | `8000` | Longest wait for one step's element or outcome |
| `SEARCHIO_FLOWS_PACE` | `1.0` | Pause between replayed steps. `1.0` is the person's pace, `0` is no pause |
| `SEARCHIO_FLOWS_RECORD_TIMEOUT_S` | `1800` | A recording that nobody ends stops after this time |
| `SEARCHIO_DEEP_SEARCH_MAX_PAGES` | `3` | Result pages a deep search reads (see 4.1) |
| `SEARCHIO_DEEP_SEARCH_DETAIL` | `3` | Top rows whose own page a deep search opens |
| `SEARCHIO_DEEP_SEARCH_RENDER` | `auto` | `auto`, `always`, or `never`: detail pages in the browser |

## 13. Good to know

- Search and reading need no keys and cost nothing. Only `research` calls a
  paid model.
- The tool never sends your credentials anywhere. Marketplace and other
  browser-backed lookups run anonymously. The one exception is a site that
  you listed for sign-in (see 11.1): its password goes to that site's login
  page.
- `searchio providers` lists every source and whether it is configured.
- `searchio doctor` is the first thing to run when something looks off.

<!-- mcp-name: io.github.IOServicesLabs/searchio -->
