from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import CodeSplitter


current_dir = Path(__file__).resolve().parent
reader = SimpleDirectoryReader(
    input_files=[
        # "../assets/info.md"
        current_dir.parent / "assets" / "demo.js"
    ]
)
documents = reader.load_data()

# parser = SentenceSplitter()
# nodes = parser.get_nodes_from_documents(documents)
# print("nodes", nodes)

# parser = MarkdownNodeParser()
# nodes = parser.get_nodes_from_documents(documents)
# print("nodes", nodes)

# llm = init_llm()
# Settings.llm = llm
# parser = MarkdownElementNodeParser()
# nodes = parser.get_nodes_from_documents(documents)
# print("nodes", nodes)

parser = CodeSplitter(
    language="javascript",
    count_mode="char",
    chunk_lines=2,
    chunk_lines_overlap=1,
    max_chars=80,
)
nodes = parser.get_nodes_from_documents(documents)
for index, node in enumerate(nodes, start=1):
    print(f"node {index}:")
    print(node.get_content())
