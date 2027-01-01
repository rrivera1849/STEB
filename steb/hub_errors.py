"""The errors that huggingface_hub raises when a request fails, for every version of it."""
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from requests.exceptions import RequestException

# The base error of the HTTP client that huggingface_hub uses: requests in 0.x,
# httpx in 1.x and httpx2 in 2.x. Read from the class, because the client is not
# a dependency of STEB. A refused connection in httpx is not even an OSError.
CLIENT_ERROR = next(base for base in HfHubHTTPError.__mro__ if base.__name__ == "HTTPError")

# LocalEntryNotFoundError: the Hub could not be reached and the file is not cached.
HUB_REQUEST_ERRORS = (HfHubHTTPError, CLIENT_ERROR, RequestException, LocalEntryNotFoundError)
