# Websites

These rules cover each automated request to a website, except a request from git, the GitHub CLI, or a package manager. They also do not cover the NVIDIA asset reads that `docs/agents/isaac-sim.md` allows for an Isaac Sim check.

- Start with a request for the `robots.txt` file of the website. Send no request that `robots.txt` forbids.
  - When that request gets a 4xx status other than 401, 403, or 429, `robots.txt` allows every request.
  - When it gets a 5xx status or no response, `robots.txt` forbids every request.
- When you find the terms of use page and `robots.txt` allows its path, read the page. Otherwise, ask the human for the terms. Send no request that the terms forbid.
- A website refuses a request when it returns 401, 403, or 429, or a page that blocks access. This includes the `robots.txt` request.
- When a website refuses a request, stop all requests to the website, its API, and its other domains.
- As the one exception, after a 429 response with a `Retry-After` header, you can retry once after that wait. When the retry succeeds, you can go on.
