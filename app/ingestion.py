import re
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


# Folder that holds the policy .md files.
# Path(__file__).parent        -> the app/ folder (where this file is)
# .parent again                -> the project folder
# / "data" / "policies"        -> project/data/policies
# This works no matter which folder you start the service from.
POLICY_DIR = Path(__file__).parent.parent / "data" / "policies"


def load_documents():
    """Read every .md file in the policy folder."""

    loader = DirectoryLoader(
        path=str(POLICY_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )

    documents = loader.load()

    # Save the file name without ".md" as the doc_id,
    # e.g. "04_business_travel_policy"
    for document in documents:
        source = document.metadata["source"]
        document.metadata["doc_id"] = Path(source).stem

    return documents


def chunk_documents(documents):
    """Split each document at its ## headings, then into smaller pieces."""

    # Step 1 splitter: cut the document at every "##" heading
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("##", "section")],
        strip_headers=False,  # keep the heading text inside the chunk
    )

    # Step 2 splitter: cut long sections into pieces of about 800 characters
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    )

    all_chunks = []

    for document in documents:

        sections = markdown_splitter.split_text(document.page_content)

        for section in sections:

            # Get the heading text, e.g. "4. Accommodation".
            # Text before the first ## heading has no heading, so we use "".
            heading = section.metadata.get("section", "")

            # Find the number at the start of the heading, e.g. "4"
            match = re.match(r"\s*(\d+)", heading)

            if match:
                section.metadata["section"] = match.group(1)  # "4"
            else:
                # Intro text before the first ## (disclaimer and title).
                # It has no section number, so it can't be cited: skip it.
                continue

            section.metadata["section_title"] = heading  # keep the full title too
            section.metadata["doc_id"] = document.metadata["doc_id"]

            # Split this section into smaller chunks (they keep the metadata)
            chunks = text_splitter.split_documents([section])
            all_chunks.extend(chunks)

    return all_chunks
