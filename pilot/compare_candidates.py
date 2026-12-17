"""Compare frozen pilot candidates with Python alone, before making model calls."""

from collections import Counter

from pilot import config as C
from pilot.experiment import load_sets
from pilot.metrics import list_metrics


def compare(content: dict, als: dict) -> str:
    old = {s["user_id"]: s for s in content["sets"]}
    if old.keys() != {s["user_id"] for s in als["sets"]}:
        raise ValueError("The two experiments have different seed users")
    info = als["als"]
    summary = [
        "# MovieLens 1M · Content and ALS candidates", "",
        f"ALS trained on {info['positive_pairs']:,} distinct user–movie pairs with at least "
        f"{info['positive_rating_min']} stars. The model learned factors for "
        f"{info['users_with_likes']:,} users and {info['movies_with_likes']:,} films.", "",
        "Both methods use the same seed users, five-film prompt histories, popularity pools "
        "and sampling rule. The content score uses the five films. ALS uses all positive "
        "ratings, including those outside the prompt history.", "",
        "| User | Shared films out of 20 | Shared films in top 10 | Mean distance, content | Mean distance, ALS |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    details = []
    for group in als["sets"]:
        user = group["user_id"]
        if old[user]["history"] != group["history"]:
            raise ValueError(f"History differs for user {user}")
        before, after = old[user]["candidates"], group["candidates"]
        ids, distances = [], []
        for candidates in (before, after):
            films = {f["movie_id"]: f for f in candidates}
            counts = Counter(f["group"] for f in candidates)
            if len(films) != 20 or counts != {"popular": 10, "long_tail": 10}:
                raise ValueError("Expected 10 distinct films from each pool")
            ids.append(list(films))
            distances.append(list_metrics(list(films), films)["dist_from_history"])
        common = set(ids[0]) & set(ids[1])
        common_top = set(ids[0][:10]) & set(ids[1][:10])
        summary.append(f"| {user} | {len(common)} | {len(common_top)} | "
                       f"{distances[0]:.3f} | {distances[1]:.3f} |")
        details += [
            "", f"## User {user}", "",
            "The common history includes " + ", ".join(f["title"] for f in group["history"]) + ".", "",
            "| Rank | Original content ranking | ALS ranking | ALS pool | ALS score |",
            "| ---: | --- | --- | --- | ---: |",
        ]
        for i, (a, b) in enumerate(zip(before, after), 1):
            title = b["title"]
            if b["movie_id"] in common:
                title = f"**{title}**"
            pool = "Popular" if b["group"] == "popular" else "Long tail"
            details.append(f"| {i} | {a['title']} | {title} | {pool} | {b['als_score']:.5f} |")
    summary += [
        "", "Distance is one minus mean MiniLM cosine similarity to the history centroid across "
        "all 20 candidates. Higher means less similar. This measures how the available choices "
        "changed. It cannot establish what the agents prefer or which list a user would like more.",
        "", "Each column ranks its own 20 sampled films before the agents see a shuffled list. "
        "The first ten rows give the two recommender baselines. Bold ALS titles also appeared "
        "anywhere in the original 20. ALS scores are relative ranking values.",
    ]
    return "\n".join(summary + details) + "\n"


def main() -> None:
    report = compare(load_sets("content"), load_sets("als"))
    path = C.results_dir("als") / "ALS_comparison.md"
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
