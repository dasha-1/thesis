using Random
using Statistics
using Printf
using Dates
using DelimitedFiles
using Distributions
using JuMP
using CPLEX

const DATA = joinpath(@__DIR__, "..", "data")
const RESULTS = joinpath(@__DIR__, "..", "results")

include("data.jl")
include("model.jl")
include("evaluate.jl")
include("saa.jl")
