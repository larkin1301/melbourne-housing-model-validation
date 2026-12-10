DEBUG = False

def log(message: str, force = False) -> None:
    if DEBUG or force:
        print(message)
    return None