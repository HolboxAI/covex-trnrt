"""The tags every COVEX launch in the Trainium account puts on what it creates.

One place, so no launcher forgets one: the run's Name, and COVEX's AWS Partner Revenue Measurement (PRM) tag, which
attributes the usage of the tagged resources to the COVEX solution (key and product code as registered in Partner
Central; the same pair is on the partner account's own resources).

A launcher passes tag_specifications(name) as run_instances' TagSpecifications. The instance, its volumes and the Spot
request each take the tags at creation: the IAM user may tag all three (checked with a run_instances dry run).
"""

from __future__ import annotations

import os

PRM_TAG_KEY = os.environ.get("COVEX_PRM_TAG_KEY", "")
PRM_TAG_VALUE = os.environ.get("COVEX_PRM_TAG_VALUE", "")
# What a Spot run_instances call creates and can tag at creation.
RESOURCE_TYPES = ("instance", "volume", "spot-instances-request")


def tags(name: str) -> list[dict]:
    """The Name and PRM tags of one run's resources."""
    if not name:
        raise ValueError("a launch needs a Name tag")
    out = [{"Key": "Name", "Value": name}]
    if PRM_TAG_KEY and PRM_TAG_VALUE:
        out.append({"Key": PRM_TAG_KEY, "Value": PRM_TAG_VALUE})
    return out


def tag_specifications(name: str, spot: bool = True) -> list[dict]:
    """run_instances' TagSpecifications for a run called `name`; spot: the Spot request is tagged too."""
    types = RESOURCE_TYPES if spot else RESOURCE_TYPES[:2]
    return [{"ResourceType": t, "Tags": tags(name)} for t in types]
