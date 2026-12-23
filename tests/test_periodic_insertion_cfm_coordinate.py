import torch

from grand_canonical_generator.model.layers.heads import InsertionCFMCoordinateHead


def _wrap(x: torch.Tensor, box: float) -> torch.Tensor:
    return torch.remainder(x + 0.5 * box, box) - 0.5 * box


def test_query_insertion_coordinate_is_periodic_translation_equivariant():
    torch.manual_seed(7)
    box = 3.4641016151377544
    head = InsertionCFMCoordinateHead(hidden_dim=16, periodic_box_size=box, num_rbf=8)
    torch.nn.init.normal_(head.pair_mlp[-1].weight, std=0.1)
    particle_h = torch.randn(5, 16)
    graph_h = torch.randn(2, 16)
    particle_x = _wrap(torch.randn(5, 3), box)
    particle_batch = torch.tensor([0, 0, 1, 1, 1])
    location_x = _wrap(torch.randn(3, 3), box)
    location_batch = torch.tensor([0, 1, 1])
    coordinate_t = torch.tensor([0.2, 0.5, 0.8])

    velocity = head(
        particle_h,
        particle_x,
        particle_batch,
        graph_h,
        location_x,
        location_batch,
        coordinate_t,
    )
    shift = torch.tensor([1.1, -0.7, 0.4])
    shifted_velocity = head(
        particle_h,
        _wrap(particle_x + shift, box),
        particle_batch,
        graph_h,
        _wrap(location_x + shift, box),
        location_batch,
        coordinate_t,
    )
    torch.testing.assert_close(shifted_velocity, velocity, atol=1e-6, rtol=1e-6)


def test_query_insertion_coordinate_preserves_uniform_base_for_empty_graph():
    head = InsertionCFMCoordinateHead(
        hidden_dim=8, periodic_box_size=3.4641016151377544, num_rbf=8
    )
    location_x = torch.randn(4, 3, requires_grad=True)
    velocity = head(
        particle_h=torch.empty(0, 8),
        particle_x=torch.empty(0, 3),
        particle_batch=torch.empty(0, dtype=torch.long),
        graph_h=torch.randn(2, 8),
        location_x=location_x,
        location_batch=torch.tensor([0, 0, 1, 1]),
        coordinate_t=torch.rand(4),
    )
    torch.testing.assert_close(velocity, torch.zeros_like(velocity))
    velocity.sum().backward()
    assert all(parameter.grad is not None for parameter in head.parameters())


def test_endpoint_helpers_wrap_to_centered_cell():
    box = 4.0
    head = InsertionCFMCoordinateHead(hidden_dim=8, periodic_box_size=box, num_rbf=8)
    location_x = torch.tensor([[1.9, -1.9, 0.0]])
    remaining = torch.tensor([[0.3, -0.3, 0.0]])
    endpoint = head.predict_endpoint(location_x, remaining)
    expected = _wrap(location_x + remaining, box)
    torch.testing.assert_close(endpoint, expected)


def test_endpoint_empty_graph_preserves_query():
    head = InsertionCFMCoordinateHead(
        hidden_dim=8, periodic_box_size=3.4641016151377544, num_rbf=8
    )
    location_x = torch.randn(3, 3)
    raw = head(
        particle_h=torch.empty(0, 8),
        particle_x=torch.empty(0, 3),
        particle_batch=torch.empty(0, dtype=torch.long),
        graph_h=torch.randn(1, 8),
        location_x=location_x,
        location_batch=torch.zeros(3, dtype=torch.long),
        coordinate_t=torch.tensor([0.1, 0.5, 0.9]),
    )
    torch.testing.assert_close(raw, torch.zeros_like(raw))
    torch.testing.assert_close(
        head.predict_endpoint(location_x, raw),
        _wrap(location_x, head.periodic_box_size),
    )


def test_interaction_cutoff_ignores_distant_particles():
    torch.manual_seed(11)
    head = InsertionCFMCoordinateHead(
        hidden_dim=8,
        periodic_box_size=4.0,
        num_rbf=8,
        rbf_max_distance=0.75,
        interaction_cutoff=0.75,
    )
    torch.nn.init.normal_(head.pair_mlp[-1].weight, std=0.1)
    location_x = torch.zeros(1, 3)
    graph_h = torch.randn(1, 8)
    coordinate_t = torch.tensor([0.5])
    near_h = torch.randn(1, 8)
    distant_h = torch.randn(1, 8)

    velocity_with_distant = head(
        particle_h=torch.cat([near_h, distant_h]),
        particle_x=torch.tensor([[0.25, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        particle_batch=torch.zeros(2, dtype=torch.long),
        graph_h=graph_h,
        location_x=location_x,
        location_batch=torch.zeros(1, dtype=torch.long),
        coordinate_t=coordinate_t,
    )
    velocity_near_only = head(
        particle_h=near_h,
        particle_x=torch.tensor([[0.25, 0.0, 0.0]]),
        particle_batch=torch.zeros(1, dtype=torch.long),
        graph_h=graph_h,
        location_x=location_x,
        location_batch=torch.zeros(1, dtype=torch.long),
        coordinate_t=coordinate_t,
    )

    torch.testing.assert_close(velocity_with_distant, velocity_near_only)
    torch.testing.assert_close(head.rbf_centers[-1], torch.tensor(0.75))


def test_geometry_residual_is_zero_initialized_and_equivariant():
    torch.manual_seed(3)
    box = 4.0
    head = InsertionCFMCoordinateHead(
        hidden_dim=8,
        periodic_box_size=box,
        num_rbf=8,
        use_geometry_residual=True,
    )
    assert head.geometry_velocity is not None
    torch.testing.assert_close(
        head.geometry_velocity.weight, torch.zeros_like(head.geometry_velocity.weight)
    )
    # Quadratic RBF spacing concentrates mass near contact.
    assert head.rbf_centers[1] < head.rbf_centers[-1] - head.rbf_centers[-2]
    torch.nn.init.normal_(head.pair_mlp[-1].weight, std=0.05)
    torch.nn.init.normal_(head.geometry_velocity.weight, std=0.05)
    particle_h = torch.randn(4, 8)
    graph_h = torch.randn(1, 8)
    particle_x = _wrap(torch.randn(4, 3), box)
    particle_batch = torch.zeros(4, dtype=torch.long)
    location_x = _wrap(torch.randn(2, 3), box)
    location_batch = torch.zeros(2, dtype=torch.long)
    coordinate_t = torch.tensor([0.3, 0.7])
    velocity = head(
        particle_h,
        particle_x,
        particle_batch,
        graph_h,
        location_x,
        location_batch,
        coordinate_t,
    )
    shift = torch.tensor([0.8, -0.5, 0.2])
    shifted = head(
        particle_h,
        _wrap(particle_x + shift, box),
        particle_batch,
        graph_h,
        _wrap(location_x + shift, box),
        location_batch,
        coordinate_t,
    )
    torch.testing.assert_close(shifted, velocity, atol=1e-6, rtol=1e-6)


def test_steric_softmin_emphasizes_nearest_neighbor():
    torch.manual_seed(5)
    box = 4.0
    head = InsertionCFMCoordinateHead(
        hidden_dim=8,
        periodic_box_size=box,
        num_rbf=8,
        use_geometry_residual=True,
        steric_aggregation="softmin",
        steric_softmin_temperature=0.05,
    )
    # Kill the structural path so only the steric residual remains.
    with torch.no_grad():
        head.pair_mlp[-1].weight.zero_()
        head.velocity_scale.fill_(0.0)
        head.geometry_velocity.weight.zero_()
        head.geometry_velocity.weight[0, 0] = 1.0
    location_x = torch.zeros(1, 3)
    graph_h = torch.zeros(1, 8)
    coordinate_t = torch.tensor([0.5])
    near = torch.tensor([[0.2, 0.0, 0.0]])
    far = torch.tensor([[1.5, 0.0, 0.0]])
    kwargs = dict(
        particle_h=torch.zeros(2, 8),
        particle_x=torch.cat([near, far], dim=0),
        particle_batch=torch.zeros(2, dtype=torch.long),
        graph_h=graph_h,
        location_x=location_x,
        location_batch=torch.zeros(1, dtype=torch.long),
        coordinate_t=coordinate_t,
    )
    softmin_both = head(**kwargs)
    near_only = head(
        particle_h=torch.zeros(1, 8),
        particle_x=near,
        particle_batch=torch.zeros(1, dtype=torch.long),
        graph_h=graph_h,
        location_x=location_x,
        location_batch=torch.zeros(1, dtype=torch.long),
        coordinate_t=coordinate_t,
    )
    # Soft-min with small tau should nearly ignore the distant neighbor.
    torch.testing.assert_close(softmin_both, near_only, atol=1e-3, rtol=1e-3)

    mean_head = InsertionCFMCoordinateHead(
        hidden_dim=8,
        periodic_box_size=box,
        num_rbf=8,
        use_geometry_residual=True,
        steric_aggregation="mean",
    )
    with torch.no_grad():
        mean_head.pair_mlp[-1].weight.zero_()
        mean_head.velocity_scale.fill_(0.0)
        mean_head.geometry_velocity.weight.copy_(head.geometry_velocity.weight)
    mean_both = mean_head(**kwargs)
    softmin_err = torch.linalg.vector_norm(softmin_both - near_only)
    mean_err = torch.linalg.vector_norm(mean_both - near_only)
    assert softmin_err < mean_err
