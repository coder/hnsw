package hnsw

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLayerNodeKeepsDiverseNeighbors(t *testing.T) {
	t.Parallel()

	center := &layerNode[int]{Node: MakeNode(0, Vector{0, 0})}
	closest := &layerNode[int]{Node: MakeNode(1, Vector{1, 0})}
	redundant := &layerNode[int]{Node: MakeNode(2, Vector{2, 0})}
	bridge := &layerNode[int]{Node: MakeNode(3, Vector{-4, 0})}
	center.addNeighbor(closest, 2, EuclideanDistance)
	center.addNeighbor(redundant, 2, EuclideanDistance)
	redundant.addNeighbor(center, 2, EuclideanDistance)
	center.addNeighbor(bridge, 2, EuclideanDistance)

	require.Equal(t, map[int]*layerNode[int]{closest.Key: closest, bridge.Key: bridge}, center.neighbors)
	require.Same(t, center, closest.inbound[center.Key])
	require.Same(t, center, bridge.inbound[center.Key])
	require.NotContains(t, redundant.neighbors, center.Key)
	require.NotContains(t, redundant.inbound, center.Key)
	require.NotContains(t, center.inbound, redundant.Key)
}

func TestLayerNodeKeepsNearestSkippedNeighbors(t *testing.T) {
	t.Parallel()

	// Points 2 and 3 are both covered by 1. Only the nearer one should
	// fill the slot left after selecting 1 and 4.
	center := &layerNode[int]{Node: MakeNode(0, Vector{0})}
	for i, x := range []float32{1, 2, 3, -4} {
		center.addNeighbor(&layerNode[int]{Node: MakeNode(i+1, Vector{x})}, 3, EuclideanDistance)
	}
	require.Len(t, center.neighbors, 3)
	require.NotContains(t, center.neighbors, 3)
	require.Contains(t, center.neighbors, 4)
}

func TestLayerNodePrunesEvenWhenDistancesAreNaN(t *testing.T) {
	t.Parallel()

	center := &layerNode[int]{Node: MakeNode(0, Vector{0})}
	for i := 1; i <= 3; i++ {
		center.addNeighbor(&layerNode[int]{Node: MakeNode(i, Vector{0})}, 2, CosineDistance)
	}
	require.Len(t, center.neighbors, 2)
}
