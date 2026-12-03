# Hosting this page on GitHub Pages (from `main`)

The page is plain static files in this folder. Because the repo root is not the site, Pages needs a small workflow:

1. Create `.github/workflows/pages.yml` with the content below (GitHub web UI: Add file, Create new file).
2. Repo Settings, Pages, Source: **GitHub Actions**.
3. Every push to `main` that touches `project-page/` redeploys. URL: https://sam-0505.github.io/MMC-Dance/

```yaml
name: Deploy project page
on:
  push:
    branches: [main]
    paths: ['project-page/**', '.github/workflows/pages.yml']
  workflow_dispatch:
permissions:
  contents: read
  pages: write
  id-token: write
concurrency:
  group: pages
  cancel-in-progress: true
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: project-page
      - id: deployment
        uses: actions/deploy-pages@v4
```
