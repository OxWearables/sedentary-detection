import argparse
from glob import glob


def save_list(filename, my_list):
    with open(filename, "w") as file:
        for item in my_list:
            file.write(f"{item}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Get lists of .cwa files from specified directories."
    )
    parser.add_argument(
        "--filedir",
        "-f",
        type=str,
        required=True,
        help="Directory containing .cwa files.",
    )
    parser.add_argument(
        "--outdir",
        "-o",
        type=str,
        required=True,
        help="Output directory to save the file list.",
    )
    args = parser.parse_args()

    save_list(f"{args.outdir}/file_list.txt", glob(args.filedir + "*.cwa"))
