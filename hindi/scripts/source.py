# List-literal expression (not assigned to a variable) -- consumed as JSON config, not imported.
[
  {
    "name": "pib_hindi",
    "seed_url": "https://pib.gov.in/",
    "url_pattern": "PressRelease"
  },
  {
    "name": "bhaskar",
    "seed_url": "https://www.bhaskar.com/",
    "url_pattern": "^(?!.*/video/).*-\\d{5,}\\.html$"  # negative lookahead excludes /video/ URLs
  },
  {
    "name": "jagran",
    "seed_url": "https://www.jagran.com/",
    "url_pattern": "-\\d{6,}\\.html$"  # regex: numeric article-id suffix before .html
  }
]