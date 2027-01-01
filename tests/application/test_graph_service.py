from unittest.mock import Mock

import pytest

from backend.application.graph.service import GraphService


def test_view_forwards_filter_and_refresh_to_bound_catalog():
    catalog = Mock()
    service = GraphService(catalog)
    assert service.get_graph_data(q="P0101", refresh=True) is catalog.get_graph_data.return_value
    catalog.get_graph_data.assert_called_once_with(q="P0101", refresh=True)


def test_export_uses_bound_catalog():
    catalog = Mock()
    assert GraphService(catalog).export_graphml() is catalog.export_graphml.return_value
    catalog.export_graphml.assert_called_once_with()


@pytest.mark.parametrize("method", ["get_graph_data", "export_graphml"])
def test_unbound_graph_never_uses_preview(method):
    with pytest.raises(FileNotFoundError, match="Measurement"):
        getattr(GraphService(None), method)()
