import pandas as pd
import numpy as np
import pickle
import re
import math
from urllib.parse import urlparse

# ── Feature extraction (runs on any URL, no internet needed) ─────────────────

SUSPICIOUS_KEYWORDS = [
    "login","signin","verify","secure","account","update","confirm",
    "banking","paypal","amazon","apple","google","microsoft","ebay",
    "password","credential","urgent","suspended","limited","unusual",
    "click","free","winner","prize","lucky","gift"
]

SHORTENERS = ["bit.ly","tinyurl","goo.gl","t.co","ow.ly","is.gd",
              "buff.ly","adf.ly","tiny.cc","shorte.st"]

def get_entropy(s):
    """Shannon entropy of a string."""
    if not s: return 0
    freq = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    return -sum((v/len(s)) * math.log2(v/len(s)) for v in freq.values())

def extract_url_features(url):
    """Extract 25 features from a URL string."""
    url = str(url).strip()
    try:
        parsed = urlparse(url if "://" in url else "http://" + url)
        domain   = parsed.netloc.lower()
        path     = parsed.path.lower()
        query    = parsed.query.lower()
        full     = url.lower()
    except:
        domain = path = query = full = url.lower()

    # Remove www
    domain_clean = re.sub(r"^www\.", "", domain)

    # Subdomains
    parts = domain_clean.split(".")
    num_subdomains = max(0, len(parts) - 2)

    # Suspicious keyword count
    kw_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in full)

    # Special characters
    special_chars = len(re.findall(r"[@\-_~%]", full))
    num_dots      = full.count(".")
    num_hyphens   = domain.count("-")
    num_at        = full.count("@")
    num_slash     = full.count("/")
    num_digits_domain = len(re.findall(r"\d", domain))

    # Digit ratio in full URL
    digits  = len(re.findall(r"\d", full))
    letters = len(re.findall(r"[a-zA-Z]", full))
    digit_ratio = digits / (letters + digits + 1)

    # Entropy
    domain_entropy = get_entropy(domain_clean)
    path_entropy   = get_entropy(path)

    # TLD
    tld = parts[-1] if parts else ""
    suspicious_tld = 1 if tld in ["tk","ml","ga","cf","gq","pw","xyz",
                                   "top","club","online","site","info"] else 0

    # Path features
    path_depth   = len([p for p in path.split("/") if p])
    has_php      = 1 if ".php"  in path else 0
    has_html     = 1 if ".html" in path else 0
    has_login    = 1 if "login" in path or "signin" in path else 0

    # IP address as domain
    is_ip = 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", domain_clean) else 0

    # URL shortener
    is_shortened = 1 if any(s in domain for s in SHORTENERS) else 0

    # HTTPS
    is_https = 1 if url.startswith("https") else 0

    # Lengths
    url_length    = len(url)
    domain_length = len(domain_clean)
    path_length   = len(path)
    query_length  = len(query)

    # Vowel ratio in domain
    vowels = len(re.findall(r"[aeiou]", domain_clean))
    vowel_ratio = vowels / (len(domain_clean) + 1)

    return {
        "url_length":          url_length,
        "domain_length":       domain_length,
        "path_length":         path_length,
        "query_length":        query_length,
        "num_subdomains":      num_subdomains,
        "num_dots":            num_dots,
        "num_hyphens":         num_hyphens,
        "num_at":              num_at,
        "num_slash":           num_slash,
        "num_digits_domain":   num_digits_domain,
        "digit_ratio":         round(digit_ratio, 4),
        "special_chars":       special_chars,
        "kw_count":            kw_count,
        "domain_entropy":      round(domain_entropy, 4),
        "path_entropy":        round(path_entropy, 4),
        "suspicious_tld":      suspicious_tld,
        "path_depth":          path_depth,
        "has_php":             has_php,
        "has_html":            has_html,
        "has_login":           has_login,
        "is_ip":               is_ip,
        "is_shortened":        is_shortened,
        "is_https":            is_https,
        "vowel_ratio":         round(vowel_ratio, 4),
        "num_subdomains_gt2":  1 if num_subdomains > 2 else 0,
    }

URL_FEATURES = list(extract_url_features("http://example.com").keys())

# ── Generate training data ────────────────────────────────────────────────────
def generate_url_dataset(n=8000):
    np.random.seed(99)

    legitimate_domains = [
        "google.com","github.com","wikipedia.org","amazon.com","youtube.com",
        "facebook.com","twitter.com","linkedin.com","reddit.com","netflix.com",
        "microsoft.com","apple.com","stackoverflow.com","medium.com","nytimes.com",
        "bbc.com","cnn.com","reuters.com","forbes.com","techcrunch.com",
        "shopify.com","stripe.com","dropbox.com","slack.com","zoom.us",
        "salesforce.com","hubspot.com","mailchimp.com","cloudflare.com","heroku.com",
    ]

    legit_paths = ["/", "/about", "/contact", "/blog", "/pricing",
                   "/docs","/help","/news","/products","/services"]

    phishing_templates = [
        "http://verify-{brand}-account-secure.{tld}/login.php",
        "http://{brand}-security-update.{tld}/confirm",
        "http://192.168.{a}.{b}/login.php",
        "http://{brand}.{fake_domain}/signin.php",
        "http://bit.ly/secure-{brand}-update",
        "http://secure-{brand}-login.{tld}/account/verify",
        "http://www.{brand}-account-suspended.com/update",
        "http://{brand}.{tld}.{fake_domain}/login",
        "http://{digits}.{tld}/free-{brand}-gift",
        "http://limited-offer-{brand}.{tld}/win",
    ]

    brands     = ["paypal","amazon","apple","google","microsoft","ebay","netflix","facebook"]
    bad_tlds   = ["tk","ml","xyz","top","club","online","pw","cf","ga","gq"]
    fake_doms  = ["secure-login","account-verify","update-now","confirm-identity",
                  "security-check","account-alert","unusual-activity"]

    urls, labels = [], []

    # Legitimate
    for _ in range(n // 2):
        dom  = np.random.choice(legitimate_domains)
        path = np.random.choice(legit_paths)
        sub  = np.random.choice(["", "www.", "blog.", "docs."], p=[0.4,0.4,0.1,0.1])
        q    = "?ref=nav" if np.random.random() < 0.2 else ""
        proto= "https://" if np.random.random() < 0.92 else "http://"
        urls.append(f"{proto}{sub}{dom}{path}{q}")
        labels.append(0)

    # Phishing
    for _ in range(n // 2):
        tmpl  = np.random.choice(phishing_templates)
        brand = np.random.choice(brands)
        tld   = np.random.choice(bad_tlds)
        fake  = np.random.choice(fake_doms)
        a, b  = np.random.randint(0,255), np.random.randint(0,255)
        digs  = "".join([str(np.random.randint(0,9)) for _ in range(6)])
        url   = (tmpl.replace("{brand}", brand)
                     .replace("{tld}", tld)
                     .replace("{fake_domain}", fake)
                     .replace("{a}", str(a))
                     .replace("{b}", str(b))
                     .replace("{digits}", digs))
        urls.append(url)
        labels.append(1)

    df = pd.DataFrame({"url": urls, "is_phishing": labels})
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def train_url_model():
    """Train URL phishing detector and save model."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, roc_auc_score
    import xgboost as xgb

    print("🔗 Training URL Phishing Detector...")

    df = generate_url_dataset(8000)
    features = pd.DataFrame([extract_url_features(u) for u in df["url"]])
    X, y = features[URL_FEATURES], df["is_phishing"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        random_state=42, eval_metric="logloss", verbosity=0
    )
    model.fit(X_train, y_train)

    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_prob)

    print(classification_report(y_test, y_pred, target_names=["Legitimate","Phishing"]))
    print(f"ROC-AUC: {auc:.4f}")

    with open("url_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("✅ Saved url_model.pkl")
    return model


def load_url_model():
    try:
        with open("url_model.pkl", "rb") as f:
            return pickle.load(f)
    except:
        return train_url_model()


def score_url(url, model):
    """Score a single URL. Returns (prob, features_dict, flags)."""
    feats = extract_url_features(url)
    row   = pd.DataFrame([feats])[URL_FEATURES]
    prob  = float(model.predict_proba(row)[0][1])

    # Human-readable flags
    flags = []
    if feats["is_ip"]:          flags.append("🔴 IP address used as domain")
    if feats["is_shortened"]:   flags.append("🔴 URL shortener detected")
    if not feats["is_https"]:   flags.append("🟡 No HTTPS encryption")
    if feats["kw_count"] >= 2:  flags.append(f"🔴 {feats['kw_count']} suspicious keywords found")
    if feats["suspicious_tld"]: flags.append("🔴 Suspicious top-level domain")
    if feats["num_subdomains"] > 2: flags.append(f"🟡 Excessive subdomains ({feats['num_subdomains']})")
    if feats["has_login"]:      flags.append("🟡 Login/signin in URL path")
    if feats["has_php"]:        flags.append("🟡 .php file detected in path")
    if feats["num_at"] > 0:     flags.append("🔴 @ symbol in URL (credential theft risk)")
    if feats["num_hyphens"] > 3:flags.append(f"🟡 Many hyphens in domain ({feats['num_hyphens']})")
    if feats["url_length"] > 75:flags.append(f"🟡 Unusually long URL ({feats['url_length']} chars)")
    if feats["domain_entropy"] > 3.8: flags.append(f"🔴 High domain entropy — looks random/generated")
    if not flags:               flags.append("✅ No suspicious patterns detected")

    return prob, feats, flags
