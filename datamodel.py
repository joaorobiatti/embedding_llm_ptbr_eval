from typing import Dict, Any, Optional, Union, List


class Document:
    def __init__(
        self,
        docid: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        max_char_print: Optional[int] = 100,
    ):
        self.docid = docid
        self.text = text
        self.metadata = metadata if metadata else {}
        self.max_char_print = max_char_print

    def set_text(self, text: str):
        self.text = text

    def get_text(self) -> str:
        return self.text

    def set_metadata(
        self, mdkey: Union[str, List[str]], mdvalue: Union[str, List[str]]
    ) -> None:
        if isinstance(mdkey, list) and isinstance(mdvalue, list):
            self.metadata.update({key: value for key, value in zip(mdkey, mdvalue)})
        return self.metadata.update({mdkey: mdvalue})

    def get_metadata_by_key(
        self,
        mdkey: Union[str, List[str]],
    ) -> Union[Dict[str, Optional[Any]], Optional[Any]]:
        if isinstance(mdkey, list):
            return {key: self.metadata.get(key, None) for key in mdkey}
        return self.metadata.get(mdkey, None)

    def get_metadata_all(self):
        return self.metadata

    def __repr__(self) -> str:
        return f"Document(docid={self.docid}, text={self.text[:self.max_char_print]}, metadata={self.metadata})"


class Query:
    def __init__(
        self,
        qid: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        max_char_print: Optional[int] = 100,
    ):
        self.qid = qid
        self.text = text
        self.metadata = metadata if metadata else {}
        self.max_char_print = max_char_print

    def set_text(self, text: str):
        self.text = text

    def get_text(self) -> str:
        return self.text

    def set_metadata(
        self, mdkey: Union[str, List[str]], mdvalue: Union[str, List[str]]
    ) -> None:
        if isinstance(mdkey, list) and isinstance(mdvalue, list):
            self.metadata.update({key: value for key, value in zip(mdkey, mdvalue)})
        return self.metadata.update({mdkey: mdvalue})

    def get_metadata_by_key(
        self,
        mdkey: Union[str, List[str]],
    ) -> Union[Dict[str, Optional[Any]], Optional[Any]]:
        if isinstance(mdkey, list):
            return {key: self.metadata.get(key, None) for key in mdkey}
        return self.metadata.get(mdkey, None)

    def get_metadata_all(self):
        return self.metadata

    def __repr__(self) -> str:
        return f"Query(qid={self.qid}, text={self.text[:self.max_char_print]}, metadata={self.metadata})"
