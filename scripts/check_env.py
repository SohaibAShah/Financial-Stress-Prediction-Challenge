for pkg in ["sklearn", "lightgbm", "xgboost", "catboost", "torch"]:
    try:
        m = __import__(pkg)
        ver = getattr(m, '__version__', 'unknown')
        print(f"{pkg}: available (version {ver})")
    except ImportError:
        print(f"{pkg}: NOT installed")
