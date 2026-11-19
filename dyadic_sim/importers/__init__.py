"""Independent dataset adapters; imports never depend on generation records."""

from dyadic_sim.importers.annomi import ADAPTER as ANNOMI
from dyadic_sim.importers.cactus import ADAPTER as CACTUS
from dyadic_sim.importers.graph2counsel import ADAPTER as GRAPH2COUNSEL
from dyadic_sim.importers.magnet import ADAPTER as MAGNET

ADAPTERS = {adapter.name: adapter for adapter in (CACTUS, MAGNET, GRAPH2COUNSEL, ANNOMI)}
