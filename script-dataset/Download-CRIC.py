import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

# CRIC Cervix collection on Figshare: classifications.csv and one article for each image
API = "https://api.figshare.com/v2"
COLLECTION = 4960286
PAGE_SIZE = 100

# Figshare refuses the requests for a while when they are too many: attempts and seconds between them
NUM_ATTEMPTS = 8
WAIT = 60


def main():
    """
        | ------------- |
        | DOWNLOAD CRIC |
        | ------------- |

        Download the CRIC Cervix collection from Figshare: classifications.csv and images (<hash>.png)

        The files already downloaded are skipped, so the script can be run again after an interruption

    """

    print("| ------------- |\n"
          "| DOWNLOAD CRIC |\n"
          "| ------------- |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    parser = argparse.ArgumentParser(description='Argument Parser')
    parser.add_argument('--output_path', type=str, required=True, help="output folder: classifications.csv and images/")
    parser.add_argument('--num_workers', type=int, default=4, help="number of parallel downloads (default: 4)")
    parameters = parser.parse_args()

    os.makedirs(os.path.join(parameters.output_path, "images"), exist_ok=True)

    # articles of the collection
    articles = []
    while len(articles) % PAGE_SIZE == 0:
        page = read_json("{}/collections/{}/articles?page_size={}&page={}".format(API, COLLECTION, PAGE_SIZE, len(articles) // PAGE_SIZE + 1))
        if len(page) == 0:
            break
        articles += page

    with ThreadPoolExecutor(max_workers=parameters.num_workers) as executor:
        list(tqdm(executor.map(lambda article: download_article(article_id=article['id'], output_path=parameters.output_path), articles),
                  total=len(articles)))

    print("\nImages: {}".format(len(os.listdir(os.path.join(parameters.output_path, "images")))))


def read_json(url: str):
    """
    Read a page of the Figshare API

    :param url: url
    :return: content
    """
    with open_url(url=url) as response:
        return json.load(response)


def open_url(url: str):
    """
    Open a url, with a new attempt after some seconds if Figshare refuses the request

    :param url: url
    :return: response
    """
    for attempt in range(1, NUM_ATTEMPTS + 1):
        try:
            return urllib.request.urlopen(url, timeout=120)
        except urllib.error.URLError as error:
            if attempt == NUM_ATTEMPTS:
                raise RuntimeError("Figshare refuses the request: run the script again later, the files already downloaded are skipped. "
                                   "File: {}".format(__file__)) from error
            time.sleep(WAIT)


def download_article(article_id: int,
                     output_path: str) -> None:
    """
    Download the files of an article of the collection

    :param article_id: article id
    :param output_path: output folder (images in the 'images' folder)
    """

    for file in read_json("{}/articles/{}".format(API, article_id))['files']:

        filename = os.path.basename(file['name'])
        path = os.path.join(output_path, "images", filename) if filename.endswith(".png") else os.path.join(output_path, filename)
        if os.path.isfile(path):
            continue

        # temporary name until the download is complete
        with open_url(url=file['download_url']) as response, open(path + ".part", 'wb') as output:
            while chunk := response.read(1 << 20):
                output.write(chunk)
        os.replace(path + ".part", path)


if __name__ == "__main__":
    main()
