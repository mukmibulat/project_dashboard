from collections import defaultdict
import random


PRIME = 1_000_003


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def generate_hash_params(num_hashes=128, p=PRIME, seed=42):
    rng = random.Random(seed)
    params = []
    seen = set()

    while len(params) < num_hashes:
        a = rng.randint(1, p - 1)
        b = rng.randint(0, p - 1)
        if (a, b) not in seen:
            seen.add((a, b))
            params.append((a, b))

    return params


def custom_signature(items, item_to_id, hash_params, p=PRIME):
    item_ids = [item_to_id[item] for item in items]
    return tuple(
        min((a * x + b) % p for x in item_ids)
        for a, b in hash_params
    )


def estimate_similarity(sig_a, sig_b):
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


def bands_of(sig, width):
    return [tuple(sig[i:i + width]) for i in range(0, len(sig), width)]


def build_index(signatures, width):
    index = defaultdict(set)

    for user, sig in signatures.items():
        for band_number, part in enumerate(bands_of(sig, width)):
            index[(band_number, part)].add(user)

    return index


def find_candidates(user, signatures, index, width):
    candidates = set()

    for band_number, part in enumerate(bands_of(signatures[user], width)):
        candidates.update(index.get((band_number, part), ()))

    candidates.discard(user)
    return candidates


class MinHashLSHIndex:
    def __init__(self, df, num_hashes=128, width=4, seed=42):
        self.num_hashes = num_hashes
        self.width = width

        pairs = df[['CustomerID', 'ProductID']].dropna().drop_duplicates().astype(str)
        self.profiles = pairs.groupby('CustomerID')['ProductID'].agg(set).to_dict()

        product_names = (
            df[['ProductID', 'ProductName']]
            .dropna()
            .drop_duplicates('ProductID')
            .astype(str)
        )
        self.product_names = dict(
            zip(product_names['ProductID'], product_names['ProductName'])
        )

        all_items = sorted({item for items in self.profiles.values() for item in items})
        self.item_to_id = {item: idx for idx, item in enumerate(all_items)}
        self.hash_params = generate_hash_params(num_hashes=num_hashes, seed=seed)

        self.signatures = {
            user: custom_signature(items, self.item_to_id, self.hash_params)
            for user, items in self.profiles.items()
        }
        self.index = build_index(self.signatures, width)

    def find_similar(self, customer_id, limit=10):
        if customer_id not in self.profiles:
            return None

        target_items = self.profiles[customer_id]
        target_sig = self.signatures[customer_id]
        candidates = find_candidates(customer_id, self.signatures, self.index, self.width)

        scored = []
        for other_id in candidates:
            other_items = self.profiles[other_id]
            minhash_sim = estimate_similarity(target_sig, self.signatures[other_id])
            exact_sim = jaccard(target_items, other_items)
            common = sorted(target_items & other_items)

            scored.append({
                'CustomerID': other_id,
                'minhash_similarity': round(minhash_sim, 4),
                'jaccard': round(exact_sim, 4),
                'common_count': len(common),
                'total_products': len(other_items),
                'common_products': common,
            })

        scored.sort(
            key=lambda item: (item['jaccard'], item['minhash_similarity'], -item['total_products']),
            reverse=True,
        )

        return {
            'CustomerID': customer_id,
            'products_count': len(target_items),
            'products': [
                {'ProductID': pid, 'ProductName': self.product_names.get(pid, '')}
                for pid in sorted(target_items)
            ],
            'candidates_count': len(candidates),
            'num_hashes': self.num_hashes,
            'band_width': self.width,
            'similar_customers': scored[:limit],
        }