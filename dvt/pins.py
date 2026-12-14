"""The revision of each model the annotators load from the Hugging Face hub.

A loader names its revision and the fetch downloads the same one, so a table
made next year comes from the weights that made it this year.
"""

HUB = {
    "facebook/dinov2-large": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
    "google/siglip2-so400m-patch16-naflex": "cc24074f717b612951c2dead130904ab9b65a81e",
    "google/siglip2-base-patch16-224": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    "facebook/dinov2-large-imagenet1k-1-layer": "79cf9d0226152e87b99d4327dc0d274556ac4e5b",
    "ustc-community/dfine-xlarge-coco": "ea4f6be7350bbe3c199ec6febc74168346cb5a68",
    "florence-community/Florence-2-large-ft": "26b734a54fdfbf9c398351eedfabb7f27fc470b7",
    "depth-anything/Depth-Anything-V2-Small-hf": "5426e4f0f36572d16453bbda7a8389317b1bef99",
    "tue-mps/ade20k_semantic_eomt_large_512": "aeb262f5a0bc609236d27f1277c3173ce57aeb27",
    "IDEA-Research/grounding-dino-base": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "facebook/sam2.1-hiera-large": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
}
