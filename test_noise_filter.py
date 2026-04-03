 from models.seg_refiner import SegRefinerWithNoiseFilter


def test_with_noise_filter():
     model = SegRefinerWithNoiseFilter(config)
    model.load_state_dict(torch.load('best_model.pth'))

    refined_mask, confidence = model.post_process(test_image, coarse_mask)