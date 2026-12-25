import time
import traceback
from functools import wraps

def retry(retries=7, delay=0):
    if retries < 1:
        raise ValueError("retries must be at least 1")

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    print(f"{func.__name__} failed with error: {e}\nMore details:")
                    traceback.print_exc()
                    if attempt == retries - 1:
                        raise
                    else:
                        print(f"Starting attempt {attempt + 2}/{retries}...")
                        if delay > 0:
                            time.sleep(delay)
        return wrapper
    return decorator