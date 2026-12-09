import torch
from torch import nn

from models.prototypes.text_prototype import (
    CategoryInfo,
    InstanceDescriptions,
    TextPrototypeBuilder,
    TextPrototypeModule,
    build_category_description_records,
    build_category_descriptions,
    parse_description_lines,
)


class MockTextEncoder(nn.Module):
    output_dim = 4

    def forward(self, texts):
        values = torch.arange(len(texts) * self.output_dim, dtype=torch.float32)
        return values.reshape(len(texts), self.output_dim)


def test_text_prototype_shapes_with_mock_encoder():
    records = [
        InstanceDescriptions("mock", 1, 11, 3, "cat", "a.jpg", ["round head", "pointed ears"]),
        InstanceDescriptions("mock", 2, 12, 7, "dog", "b.jpg", ["long muzzle", "four legs"]),
    ]
    builder = TextPrototypeBuilder(input_dim=4, output_dim=6, pca_components=0)
    module = TextPrototypeModule(text_encoder=MockTextEncoder(), prototype_builder=builder)

    prototypes, class_ids, debug = module(records)

    assert prototypes.shape == (2, 6)
    assert class_ids.tolist() == [3, 7]
    assert len(debug["texts"]) == 4
    assert torch.allclose(prototypes.norm(dim=1), torch.ones(2), atol=1e-6)


def test_text_prototype_defaults_keep_clip_dimension_without_projection():
    records = [
        InstanceDescriptions("mock", 1, 11, 3, "cat", "a.jpg", ["round head", "pointed ears"]),
        InstanceDescriptions("mock", 2, 12, 7, "dog", "b.jpg", ["long muzzle", "four legs"]),
    ]
    module = TextPrototypeModule(text_encoder=MockTextEncoder(), pca_components=0)

    prototypes, class_ids, debug = module(records)

    assert prototypes.shape == (2, 4)
    assert debug["projected_features"].shape == (4, 4)
    assert isinstance(module.prototype_builder.projection, nn.Identity)
    assert class_ids.tolist() == [3, 7]


def test_parse_description_lines_fills_missing_views():
    descriptions = parse_description_lines("shape: elongated body\nparts: fins", "fish")

    assert len(descriptions) == 6
    assert descriptions[0] == "elongated body"
    assert descriptions[1] == "fins"
    assert "fish" in descriptions[-1]


def test_category_name_records_generate_multiview_descriptions():
    records = build_category_description_records(
        "FISH",
        [CategoryInfo(id=1, name="fish", supercategory="none")],
    )

    assert len(records) == 1
    assert records[0].dataset == "FISH"
    assert records[0].category_id == 1
    assert records[0].category_name == "fish"
    assert records[0].image_id is None
    assert len(records[0].descriptions) == 9
    assert all("fish" in text for text in records[0].descriptions)


def test_category_name_records_work_with_text_prototype_module():
    records = build_category_description_records("FISH", [(1, "fish"), (2, "shark")])
    builder = TextPrototypeBuilder(input_dim=4, output_dim=6, pca_components=0)
    module = TextPrototypeModule(text_encoder=MockTextEncoder(), prototype_builder=builder)

    prototypes, class_ids, debug = module(records)

    assert prototypes.shape == (2, 6)
    assert class_ids.tolist() == [1, 2]
    assert len(debug["texts"]) == 18
    assert debug["role_text_prototypes"].shape == (2, 6)


def test_category_descriptions_include_domain_hint():
    descriptions = build_category_descriptions("fish", dataset_name="FISH")

    assert len(descriptions) == 6
    assert "underwater fish detection dataset" in descriptions[0]
