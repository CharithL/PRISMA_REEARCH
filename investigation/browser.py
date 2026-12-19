"""Fresh browser session for opt-in dynamic reading. No login profile."""

import os
from urllib.parse import urlsplit


def render(url, allowed):
    from playwright.sync_api import Error, sync_playwright

    if not allowed(url):
        raise ValueError("Unapproved research host")
    origin = urlsplit(url).netloc
    try:
        with sync_playwright() as engine:
            browser = engine.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
            try:
                context = browser.new_context(
                    accept_downloads=False, service_workers="block"
                )

                def intercept(route):
                    req = route.request
                    if (
                        req.method != "GET"
                        or req.resource_type
                        not in ("document", "script", "xhr", "fetch", "stylesheet")
                        or not allowed(req.url)
                        or urlsplit(req.url).netloc != origin
                    ):
                        route.abort()
                    else:
                        route.continue_()

                context.route("**/*", intercept)
                context.route_web_socket("**/*", lambda ws: ws.close())
                page = context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_function(
                    "document.body && document.body.innerText.length>150", timeout=12000
                )
                if not allowed(page.url) or urlsplit(page.url).netloc != origin:
                    raise ValueError("Unexpected navigation")
                return page.content()
            finally:
                browser.close()
    except Error as exc:
        raise ValueError("Browser retrieval failed") from exc
