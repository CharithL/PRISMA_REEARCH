"""Optional Playwright regression test against a local Studio with saved research."""

import os

from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        for width, height in ((390, 844), (1366, 900)):
            page = browser.new_page(viewport={"width": width, "height": height})
            errors = []
            page.on("pageerror", lambda exc, errors=errors: errors.append(str(exc)))
            page.goto("http://127.0.0.1:8765/")
            page.locator(".cards button").nth(1).click()
            assert "remote work" in page.input_value("#question")
            assert page.evaluate("document.documentElement.scrollWidth") <= width
            page.click("#options")
            assert page.is_visible("#settings")
            page.click("#library")
            page.locator("#list button").first.click()
            page.wait_for_selector("#results:not([hidden])")
            for name in ("Sources", "Graph", "Review log", "Report"):
                page.get_by_role("button", name=name, exact=True).click()
                assert page.evaluate("document.documentElement.scrollWidth") <= width, (
                    name
                )
            with page.expect_download() as download:
                page.click("#save")
            assert download.value.suggested_filename == "prisma.zip"
            page.click("#lab")
            page.click("#calc button")
            page.wait_for_selector("#output h3")
            assert "Within tolerance" in page.inner_text("#output")
            assert not errors, errors
            page.close()
            print(f"Passed at {width}px")
        browser.close()


if __name__ == "__main__":
    main()
