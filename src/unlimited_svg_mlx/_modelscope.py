"""Download a public ModelScope checkpoint in a direct-network subprocess."""

import sys

from modelscope_hub import HubApi

if __name__ == "__main__":
    root = HubApi(endpoint="https://modelscope.cn").download_repo(
        sys.argv[1], "model", revision=sys.argv[2]
    )
    print(root)
