module DistributedExt

import Distributed

using HomotopyContinuation: HomotopyContinuation
const HCN = HomotopyContinuation

include("DistributedExt/distributed_map.jl")
include("DistributedExt/monodromy.jl")

end
