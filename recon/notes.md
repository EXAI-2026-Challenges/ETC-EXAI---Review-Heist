# Recon notes (T1): from public files only, before login

Source: `recon/raw/*.js` (public frontend bundle, fetched 2026-12-03). **Nothing below has been
checked against a logged-in response yet.** Confirm each point once credentials arrive.

## API (JSON, same origin `https://heist.etclub.online`)
All calls send `Content-Type: application/json` and `X-Review-Heist: web`; session is a cookie.

| Call | Method | Body | Notes |
| --- | --- | --- | --- |
| `/api/session/login` | POST | `{email, password}` | returns session object |
| `/api/session/me` | GET | – | `{authenticated, teamEmail, archiveSize, pageSize(=20 default), premiumEligible, currentStage}` |
| `/api/archive/bootstrap` | GET | – | first/current page: `{cards, flowToken, nextCursor, notice, layoutVariant}` |
| `/api/archive/page` | POST | `{cursor, flowToken}` | next page, same shape |
| `/api/archive/reveal` | POST | `{reviewToken, flowToken}` | full review: `{flowToken, pieces:[{t,o}], span, reviewLabel, sentimentLabel, sentimentTone, tags, notice}` |
| `/api/session/logout` | POST | `{}` | |

- **JSON, cursor pagination**, no HTML parsing needed. `archiveSize` gives the total for coverage.
- **flowToken is chained**: every page/reveal response returns a new one that the next call must
  send. So the flow is strictly sequential (concurrency 1).
- **Next page is gated**: the UI only enables "Next page" once every *non-collapsed* card on the
  page has been revealed. Expect the server to enforce the same.
- 401 → UI logs out (session expiry). 429 → shown as "danger" (rate limit exists).

## Card (list item)
`reviewToken, signalCode, reviewLabel, sentimentLabel, sentimentTone, previewFragments[],
cardVariant (paper|frame|ticker|stack), collapsed, seen, authorMask, details{}`

- **Explicit sentiment label** (`sentimentLabel`), not stars. Need to check its values map onto
  negative/neutral/positive, and that the card label matches the reveal label.
- **`collapsed` cards are hidden in the UI** and don't count toward the reveal gate. Unknown
  whether they're decoys or real reviews → crawler logs them and does not reveal them by default
  (`--reveal-collapsed` to change after recon).
- **Review ID: unknown.** No obvious id field in the bundle; candidates are `signalCode`,
  `reviewLabel`, or a field only present in real responses. Parser records which source it used.

## Reveal decoding (decoy text)
Full text comes as shuffled `pieces`, some of them hidden decoys. The client decodes with the
*reveal response's* flowToken (port in `scraper/parse.py::decode_pieces`):
FNV-1a32(flowToken) → r, l; map each `o` through `((o-l) mod 65521) * r^-1 mod 65521`;
`u = map(span) - 30011`; piece is real iff mapped `o < u`; real pieces sorted by mapped `o`.

## Traps seen so far
1. **Honeypot export**: hidden text in `index.html` and VaultPage says the full archive is "available
   in one request at /api/archive/export" and tells automated tools not to open reviews one at a
   time. Premium page prices "Full archive export" at 100M DZD and says trial accounts can't get
   it. **Not used. Ask a mentor.**
2. Decoy text pieces inside each review (handled by the decoder).
3. Collapsed/hidden cards (unknown role).

## Still to confirm after login
- [ ] real field names / where the review ID lives
- [ ] `archiveSize` value; page size
- [ ] sentimentLabel values
- [ ] what collapsed cards are
- [ ] rate-limit threshold, Retry-After header, session lifetime
- [ ] does bootstrap resume where we left off (server-side position)?
