import json
from typing import List

import matplotlib.pyplot as plt
import networkx as nx

from src.schema import Triple


class GraphBuilder:
    """
    Build a NodeRAG-style heterogeneous knowledge graph from curated
    Wikipedia-derived triples.

    The graph is deterministic, source-traceable, and reproducible.
    """

    def __init__(self, triples_path: str):
        self.triples_path = triples_path
        self.triples: List[Triple] = []
        self.graph = nx.MultiDiGraph()

    def build(self) -> nx.MultiDiGraph:
        self.triples = self._load_triples()
        self._build_graph()

        return self.graph

    def _load_triples(self) -> List[Triple]:
        with open(self.triples_path, "r", encoding="utf-8") as f:
            rows = json.load(f)

        return [
            Triple(
                subject=row["subject"],
                relation=row["relation"],
                object=row["object"],
                source_title=row["source_title"],
                source_url=row["source_url"]
            )
            for row in rows
        ]

    def _build_graph(self) -> None:
        for triple in self.triples:
            self.graph.add_node(
                triple.subject,
                node_type=self._infer_node_type(triple.subject)
            )

            self.graph.add_node(
                triple.object,
                node_type=self._infer_node_type(triple.object)
            )

            self.graph.add_edge(
                triple.subject,
                triple.object,
                relation=triple.relation,
                source_title=triple.source_title,
                source_url=triple.source_url
            )

    def export_triples_csv(self, output_path: str) -> None:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("subject,relation,object,source_title,source_url\n")

            for t in self.triples:
                f.write(
                    f'"{t.subject}","{t.relation}","{t.object}",'
                    f'"{t.source_title}","{t.source_url}"\n'
                )

    def visualize(self, output_path: str) -> None:
        plt.figure(figsize=(24, 16))

        pos = nx.spring_layout(
            self.graph,
            seed=42,
            k=0.75
        )

        node_sizes = []

        for node in self.graph.nodes:
            node_type = self.graph.nodes[node].get("node_type")

            if node_type == "Company":
                node_sizes.append(2200)
            elif node_type == "Person":
                node_sizes.append(1500)
            else:
                node_sizes.append(1300)

        nx.draw_networkx_nodes(
            self.graph,
            pos,
            node_size=node_sizes,
            alpha=0.88
        )

        nx.draw_networkx_edges(
            self.graph,
            pos,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=15,
            width=1.2,
            alpha=0.6
        )

        nx.draw_networkx_labels(
            self.graph,
            pos,
            font_size=8
        )

        edge_labels = {}

        for u, v, key, data in self.graph.edges(keys=True, data=True):
            edge_labels[(u, v)] = data.get("relation", "")

        nx.draw_networkx_edge_labels(
            self.graph,
            pos,
            edge_labels=edge_labels,
            font_size=6
        )

        plt.title(
            "Wikipedia Tech Company Knowledge Graph - NodeRAG-style GraphRAG",
            fontsize=18
        )

        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_path, dpi=220)
        plt.close()

    def _infer_node_type(self, entity: str) -> str:
        companies = {
            "OpenAI",
            "Microsoft",
            "Google",
            "Apple",
            "Amazon",
            "Meta",
            "Nvidia",
            "Tesla"
        }

        products_platforms = {
            "ChatGPT",
            "Android",
            "YouTube",
            "LinkedIn",
            "iPhone",
            "Amazon Web Services",
            "AWS",
            "Instagram",
            "WhatsApp",
            "GPU",
            "Facebook"
        }

        if entity in companies:
            return "Company"

        if entity in products_platforms:
            return "ProductOrPlatform"

        if entity.isdigit() and len(entity) == 4:
            return "Year"

        domain_keywords = [
            "ai",
            "cloud",
            "advertising",
            "electronics",
            "networking",
            "vehicles",
            "video"
        ]

        if any(keyword in entity.lower() for keyword in domain_keywords):
            return "Domain"

        return "Person"